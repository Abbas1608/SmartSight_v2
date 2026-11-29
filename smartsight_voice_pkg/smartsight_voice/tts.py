"""Text-to-speech: engines + audio sinks + phrase cache.

 engine  : piper (default, piper-tts)  |  sherpa (sherpa-onnx < 2.0, Piper voices)  |  espeak (robotic fallback)  |  dryrun
 sink    : aplay (ALSA, kills instantly on pre-emption)  |  sounddevice  |  wav (files, for demos)  |  dryrun
 cache   : pre-rendered phrases (disk, read-only at runtime) + small RAM LRU  -> near-zero latency for templated alerts

Your 'proper voice' goes in config.yaml -> tts.voice_model (see docs/TTS_GUIDE.md).
"""
from __future__ import annotations

import hashlib
import os
import re
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .config import resolve_path


class TTSUnavailable(RuntimeError):
    pass


def _log(msg: str) -> None:
    print("[smartsight.tts] " + msg, file=sys.stderr)


# =============================================================== phrase cache
class PhraseCache:
    """text -> (pcm int16 mono, sample_rate). RAM LRU in front of an optional disk folder."""

    def __init__(self, voice_id: str, disk_dir: Optional[str] = None, ram_mb: float = 16.0, write_disk: bool = False):
        self.voice_id = voice_id
        self.disk_dir = disk_dir
        self.write_disk = write_disk
        self.ram_cap = int(ram_mb * 1024 * 1024)
        self._ram: "OrderedDict[str, Tuple[bytes, int]]" = OrderedDict()
        self._ram_bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def key(self, text: str) -> str:
        return hashlib.sha1(("%s|%s" % (self.voice_id, text)).encode("utf-8")).hexdigest()[:24]

    def _path(self, k: str) -> Optional[str]:
        return os.path.join(self.disk_dir, k + ".pcm") if self.disk_dir else None

    def get(self, text: str) -> Optional[Tuple[bytes, int]]:
        k = self.key(text)
        with self._lock:
            if k in self._ram:
                self._ram.move_to_end(k)
                self.hits += 1
                return self._ram[k]
        p = self._path(k)
        if p and os.path.isfile(p):
            try:
                with open(p, "rb") as f:
                    data = f.read()
                sr = struct.unpack_from("<I", data, 0)[0]
                item = (data[4:], sr)
                self._remember(k, item)
                self.hits += 1
                return item
            except (OSError, struct.error):
                pass
        self.misses += 1
        return None

    def put(self, text: str, pcm: bytes, sr: int, force_disk: bool = False) -> None:
        if not pcm:
            return
        k = self.key(text)
        self._remember(k, (pcm, sr))
        p = self._path(k)
        if p and (self.write_disk or force_disk):
            try:
                os.makedirs(self.disk_dir, exist_ok=True)
                tmp = p + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(struct.pack("<I", sr) + pcm)
                os.replace(tmp, p)
            except OSError as e:
                _log("cache write failed: %s" % e)

    def _remember(self, k: str, item: Tuple[bytes, int]) -> None:
        with self._lock:
            if k in self._ram:
                self._ram_bytes -= len(self._ram[k][0])
            self._ram[k] = item
            self._ram.move_to_end(k)
            self._ram_bytes += len(item[0])
            while self._ram_bytes > self.ram_cap and len(self._ram) > 1:
                _, old = self._ram.popitem(last=False)
                self._ram_bytes -= len(old[0])


# =============================================================== sinks
class AudioSink:
    def open(self, sample_rate: int) -> None: ...
    def write(self, pcm: bytes, cancel: threading.Event) -> bool: ...   # False -> aborted
    def close(self) -> bool: ...                                         # drain; False -> aborted
    def abort(self) -> None: ...


def _slices(pcm: bytes, sr: int, ms: int = 40) -> Iterator[bytes]:
    step = max(2, int(sr * ms / 1000) * 2)
    for i in range(0, len(pcm), step):
        yield pcm[i:i + step]


class AplaySink(AudioSink):
    """Streams raw PCM to `aplay`. Killing the process stops sound immediately (pre-emption)."""

    def __init__(self, device: str = "plughw:1,0", buffer_ms: int = 80, cmd: str = "aplay"):
        self.device, self.buffer_ms, self.cmd = device, buffer_ms, cmd
        self._proc: Optional[subprocess.Popen] = None
        self._aborted = False
        self._sr = 22050

    def open(self, sample_rate: int) -> None:
        self._aborted = False
        self._sr = sample_rate
        argv = [self.cmd, "-q", "-D", self.device, "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1",
                "--buffer-time=%d" % (self.buffer_ms * 1000), "-"]
        try:
            self._proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise TTSUnavailable("'%s' not found. Install it: sudo apt install alsa-utils" % self.cmd)

    def write(self, pcm: bytes, cancel: threading.Event) -> bool:
        p = self._proc
        if p is None or p.stdin is None:
            return False
        for part in _slices(pcm, self._sr):
            if cancel.is_set() or self._aborted:
                return False
            try:
                p.stdin.write(part)
                p.stdin.flush()
            except (BrokenPipeError, ValueError, OSError):
                return False
        return True

    def close(self) -> bool:
        p = self._proc
        if p is None:
            return False
        try:
            if p.stdin:
                p.stdin.close()
            p.wait(timeout=30)
        except Exception:
            self.abort()
        self._proc = None
        return not self._aborted

    def abort(self) -> None:
        self._aborted = True
        p = self._proc
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass


class SoundDeviceSink(AudioSink):
    """Optional: `pip install sounddevice` (needs libportaudio2). Useful on a laptop."""

    def __init__(self, device: Optional[str] = None):
        try:
            import sounddevice  # noqa: F401
        except Exception as e:
            raise TTSUnavailable("sounddevice not available: %s" % e)
        self.device = device or None
        self._stream = None
        self._aborted = False
        self._sr = 22050

    def open(self, sample_rate: int) -> None:
        import sounddevice as sd
        self._aborted = False
        self._sr = sample_rate
        self._stream = sd.RawOutputStream(samplerate=sample_rate, channels=1, dtype="int16", device=self.device)
        self._stream.start()

    def write(self, pcm: bytes, cancel: threading.Event) -> bool:
        for part in _slices(pcm, self._sr):
            if cancel.is_set() or self._aborted or self._stream is None:
                return False
            try:
                self._stream.write(part)
            except Exception:
                return False
        return True

    def close(self) -> bool:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop(); s.close()
            except Exception:
                pass
        return not self._aborted

    def abort(self) -> None:
        self._aborted = True
        s = self._stream
        if s is not None:
            try:
                s.abort()
            except Exception:
                pass


class WavDirSink(AudioSink):
    """Writes each utterance to <dir>/NNN.wav - for demos, tests and listening without a sound card."""

    def __init__(self, directory: str):
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self._buf = bytearray()
        self._sr = 22050
        self._n = len([f for f in os.listdir(directory) if f.endswith(".wav")])
        self.last_path: Optional[str] = None
        self.label = ""

    def open(self, sample_rate: int) -> None:
        self._sr, self._buf = sample_rate, bytearray()

    def write(self, pcm: bytes, cancel: threading.Event) -> bool:
        if cancel.is_set():
            return False
        self._buf += pcm
        return True

    def close(self) -> bool:
        import wave
        self._n += 1
        slug = re.sub(r"[^a-z0-9]+", "_", self.label.lower()).strip("_")[:40]
        path = os.path.join(self.dir, "%03d_%s.wav" % (self._n, slug) if slug else "%03d.wav" % self._n)
        with wave.open(path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(self._sr)
            w.writeframes(bytes(self._buf))
        self.last_path = path
        return True

    def abort(self) -> None:
        pass


class DryRunSink(AudioSink):
    """Pretends to play: sleeps for the audio duration (interruptible)."""

    def __init__(self) -> None:
        self._sr = 16000
        self._aborted = False

    def open(self, sample_rate: int) -> None:
        self._sr, self._aborted = sample_rate, False

    def write(self, pcm: bytes, cancel: threading.Event) -> bool:
        end = time.monotonic() + len(pcm) / 2.0 / self._sr
        while time.monotonic() < end:
            if cancel.is_set() or self._aborted:
                return False
            time.sleep(0.01)
        return True

    def close(self) -> bool:
        return not self._aborted

    def abort(self) -> None:
        self._aborted = True


# =============================================================== engines
class TTSEngine:
    name = "base"

    def __init__(self, sink: AudioSink, cache: PhraseCache):
        self.sink, self.cache = sink, cache
        self.sample_rate = 22050

    def _synth_chunks(self, text: str) -> Iterator[Tuple[bytes, int]]:
        raise NotImplementedError

    def render(self, text: str) -> Tuple[bytes, int]:
        """Synthesize to memory (no playback). Used by prebuild and tests."""
        parts, sr = [], self.sample_rate
        for pcm, sr in self._synth_chunks(text):
            parts.append(pcm)
        return b"".join(parts), sr

    def speak(self, text: str, cancel: threading.Event) -> bool:
        """Blocks until spoken or cancelled. Returns True if spoken completely."""
        hit = self.cache.get(text)
        opened, parts, sr = False, [], self.sample_rate
        label = getattr(self.sink, "label", None)
        if label is not None:
            self.sink.label = text
        try:
            chunks = iter([hit]) if hit else self._synth_chunks(text)
            for pcm, sr in chunks:
                if cancel.is_set():
                    return False
                if not opened:
                    self.sink.open(sr)
                    opened = True
                if not self.sink.write(pcm, cancel):
                    return False
                if not hit:
                    parts.append(pcm)
            done = self.sink.close() if opened else True
            opened = False
        finally:
            if opened:
                self.sink.abort()
                self.sink.close()
        if done and not cancel.is_set():
            if parts:
                self.cache.put(text, b"".join(parts), sr)
            return True
        return False

    def stop(self) -> None:
        self.sink.abort()


class PiperTTS(TTSEngine):
    name = "piper"

    def __init__(self, cfg: Dict[str, Any], sink: AudioSink):
        t = cfg["tts"]
        model = resolve_path(cfg, t["voice_model"])
        if not model or not os.path.isfile(model):
            raise TTSUnavailable("Piper voice not found: %s  (see docs/TTS_GUIDE.md, or run scripts/download_voice.sh)" % model)
        conf = resolve_path(cfg, t.get("voice_config")) or model + ".json"
        try:
            from piper import PiperVoice, SynthesisConfig
        except Exception as e:
            raise TTSUnavailable("piper-tts is not installed (pip install piper-tts): %s" % e)
        self.voice = PiperVoice.load(model, config_path=conf if os.path.isfile(conf) else None)
        self.syn = SynthesisConfig(speaker_id=t.get("speaker_id"), length_scale=1.0 / max(0.3, float(t["speed"])),
                                   noise_scale=t["noise_scale"], noise_w_scale=t["noise_w"], volume=t["volume"])
        voice_id = "piper:%s:%s:%s:%s:%s:%s" % (os.path.basename(model), t["speed"], t["noise_scale"], t["noise_w"],
                                                 t["volume"], t.get("speaker_id"))
        cache = PhraseCache(voice_id, resolve_path(cfg, t["cache_dir"]), t["ram_cache_mb"], t["write_cache"])
        super().__init__(sink, cache)
        self.sample_rate = self.voice.config.sample_rate

    def _synth_chunks(self, text: str) -> Iterator[Tuple[bytes, int]]:
        for c in self.voice.synthesize(text, syn_config=self.syn):
            yield c.audio_int16_bytes, c.sample_rate


class SherpaTTS(TTSEngine):
    """sherpa-onnx with a Piper (VITS) voice folder: <voice_model>=.onnx, tokens.txt + espeak-ng-data beside it.
    Requires sherpa-onnx < 2.0 (2.x removed the built-in espeak front-end):  pip install "sherpa-onnx<2"
    """
    name = "sherpa"

    def __init__(self, cfg: Dict[str, Any], sink: AudioSink):
        t = cfg["tts"]
        model = resolve_path(cfg, t["voice_model"])
        if not model or not os.path.isfile(model):
            raise TTSUnavailable("voice model not found: %s" % model)
        d = os.path.dirname(model)
        try:
            import sherpa_onnx
        except Exception as e:
            raise TTSUnavailable("sherpa-onnx not installed (pip install 'sherpa-onnx<2'): %s" % e)
        if int(sherpa_onnx.__version__.split(".")[0]) >= 2:
            raise TTSUnavailable("sherpa-onnx %s has no espeak front-end; install 'sherpa-onnx<2' or use engine: piper"
                                 % sherpa_onnx.__version__)
        vits = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=model, tokens=os.path.join(d, "tokens.txt"), data_dir=os.path.join(d, "espeak-ng-data"),
            noise_scale=t["noise_scale"], noise_scale_w=t["noise_w"])
        conf = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
            vits=vits, num_threads=int(t["num_threads"]), provider="cpu"))
        self.tts = sherpa_onnx.OfflineTts(conf)
        self.speed = float(t["speed"])
        self.sid = int(t.get("speaker_id") or 0)
        voice_id = "sherpa:%s:%s:%s" % (os.path.basename(model), t["speed"], self.sid)
        cache = PhraseCache(voice_id, resolve_path(cfg, t["cache_dir"]), t["ram_cache_mb"], t["write_cache"])
        super().__init__(sink, cache)
        self.sample_rate = self.tts.sample_rate

    def _synth_chunks(self, text: str) -> Iterator[Tuple[bytes, int]]:
        import numpy as np
        audio = self.tts.generate(text, sid=self.sid, speed=self.speed)
        pcm = (np.clip(np.asarray(audio.samples, dtype=np.float32), -1, 1) * 32767).astype("<i2").tobytes()
        yield pcm, audio.sample_rate


class EspeakTTS(TTSEngine):
    """Robotic but dependency-free fallback:  sudo apt install espeak-ng"""
    name = "espeak"

    def __init__(self, cfg: Dict[str, Any], sink: AudioSink, binary: str = "espeak-ng"):
        t = cfg["tts"]
        self.bin, self.voice, self.wpm = binary, t["espeak_voice"], int(t["espeak_speed_wpm"])
        try:
            subprocess.run([self.bin, "--version"], capture_output=True, timeout=5, check=True)
        except Exception:
            raise TTSUnavailable("espeak-ng not found (sudo apt install espeak-ng)")
        cache = PhraseCache("espeak:%s:%s" % (self.voice, self.wpm), resolve_path(cfg, t["cache_dir"]),
                            t["ram_cache_mb"], t["write_cache"])
        super().__init__(sink, cache)

    def _synth_chunks(self, text: str) -> Iterator[Tuple[bytes, int]]:
        p = subprocess.run([self.bin, "-v", self.voice, "-s", str(self.wpm), "--stdout", text],
                           capture_output=True, timeout=15)
        data = p.stdout
        if len(data) <= 44:
            return
        sr = struct.unpack_from("<I", data, 24)[0]     # streamed WAV headers carry bogus sizes: read raw
        self.sample_rate = sr
        yield data[44:], sr


class DryRunTTS(TTSEngine):
    """No audio: prints what would be spoken and simulates the speaking time. For laptops / CI."""
    name = "dryrun"

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, sink: Optional[AudioSink] = None, quiet: bool = False):
        super().__init__(sink or DryRunSink(), PhraseCache("dryrun"))
        self.sample_rate = 16000
        self.quiet = quiet
        self.spoken: List[str] = []

    def _synth_chunks(self, text: str) -> Iterator[Tuple[bytes, int]]:
        secs = 0.25 + 0.30 * len(text.split())
        yield b"\x00\x00" * int(16000 * secs), 16000

    def speak(self, text: str, cancel: threading.Event) -> bool:
        if not self.quiet:
            print("   \U0001F50A %s" % text, flush=True)
        self.sink.open(16000)
        ok = True
        for pcm, _ in self._synth_chunks(text):
            ok = self.sink.write(pcm, cancel)
        self.sink.close()
        if ok and not cancel.is_set():
            self.spoken.append(text)
            return True
        return False


# =============================================================== factories
def make_sink(cfg: Dict[str, Any]) -> AudioSink:
    a = cfg["audio"]
    kind = a["sink"]
    if kind == "aplay":
        return AplaySink(a["device"], a["buffer_ms"])
    if kind == "sounddevice":
        return SoundDeviceSink(a.get("device") if a.get("device") not in (None, "", "default") else None)
    if kind == "wav":
        return WavDirSink(resolve_path(cfg, a.get("wav_dir", "demo_audio")))
    return DryRunSink()


def make_tts(cfg: Dict[str, Any], engine: Optional[str] = None, fallback: bool = True) -> TTSEngine:
    """Build the configured engine; if it is unavailable fall back to espeak, then dry-run (never crash)."""
    name = engine or cfg["tts"]["engine"]
    chain = [name] + [e for e in ("espeak", "dryrun") if e != name] if fallback else [name]
    errors = []
    for eng in chain:
        try:
            if eng == "dryrun":
                return DryRunTTS(cfg)
            sink = make_sink(cfg)
            if eng == "piper":
                return PiperTTS(cfg, sink)
            if eng == "sherpa":
                return SherpaTTS(cfg, sink)
            if eng == "espeak":
                return EspeakTTS(cfg, sink)
            raise TTSUnavailable("unknown engine %r" % eng)
        except TTSUnavailable as e:
            errors.append("%s: %s" % (eng, e))
            _log("engine '%s' unavailable -> %s" % (eng, e))
    raise TTSUnavailable("; ".join(errors))


def prebuild(engine: TTSEngine, phrases: List[str], cache_dir: str, progress: bool = True) -> int:
    """Render phrases into the disk cache (run once at install time, not in the field)."""
    engine.cache.disk_dir = cache_dir
    n = 0
    for i, ph in enumerate(phrases, 1):
        if engine.cache.get(ph) and os.path.isfile(engine.cache._path(engine.cache.key(ph)) or ""):
            continue
        pcm, sr = engine.render(ph)
        engine.cache.put(ph, pcm, sr, force_disk=True)
        n += 1
        if progress and (i % 25 == 0 or i == len(phrases)):
            print("  prebuilt %d/%d" % (i, len(phrases)), flush=True)
    return n
