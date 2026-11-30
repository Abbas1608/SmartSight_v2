import http.server
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import time

from typing import Any

import pytest

try:
    from .conftest import FakeTTS, det
except ImportError:
    from conftest import FakeTTS, det
from smartsight_voice import VoiceAssistant
from smartsight_voice.config import load_config
from smartsight_voice.llm import LLM, Backend, ServerBackend, clean, keeps_keywords
from smartsight_voice.sim import SCENARIOS
from smartsight_voice.sources import UdpSource
from smartsight_voice.tts import (AplaySink, DryRunTTS, EspeakTTS, PhraseCache, TTSEngine, TTSUnavailable,
                                  WavDirSink, make_tts)


# ------------------------------------------------------------------ cache
def test_phrase_cache_ram_lru_and_disk(tmp_path):
    c = PhraseCache("v1", str(tmp_path), ram_mb=0.0001, write_disk=True)
    c.put("a", b"\x01\x00" * 100, 22050)
    c.put("b", b"\x02\x00" * 100, 22050)
    assert c.get("b") == (b"\x02\x00" * 100, 22050)
    assert c.get("a") == (b"\x01\x00" * 100, 22050)         # evicted from RAM, read back from disk
    assert PhraseCache("other-voice", str(tmp_path)).get("a") is None    # different voice -> different key


class SynthTTS(TTSEngine):
    name = "synth"
    calls = 0

    def _synth_chunks(self, text):
        SynthTTS.calls += 1
        yield b"\x10\x00" * 2205, 22050
        yield b"\x20\x00" * 2205, 22050


def test_engine_speaks_streams_and_caches(tmp_path):
    sink = WavDirSink(str(tmp_path))
    eng = SynthTTS(sink, PhraseCache("t"))
    ev = threading.Event()
    SynthTTS.calls = 0
    assert eng.speak("hello", ev) and eng.speak("hello", ev)
    assert SynthTTS.calls == 1                                # second time came from the cache
    assert len(os.listdir(tmp_path)) == 2


def test_engine_cancel_returns_false_and_skips_cache(tmp_path):
    eng = SynthTTS(WavDirSink(str(tmp_path)), PhraseCache("t"))
    ev = threading.Event(); ev.set()
    assert eng.speak("hi", ev) is False
    assert eng.cache.get("hi") is None


# ------------------------------------------------------------------ aplay sink (fake aplay)
def _fake_bin(tmp_path, name, body):
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


@pytest.mark.skipif(sys.platform == "win32", reason="aplay is Linux ALSA specific")
def test_aplay_sink_streams_and_aborts(tmp_path):
    out = tmp_path / "got.raw"
    fake = _fake_bin(tmp_path, "aplay", 'cat > "%s"\n' % out)
    eng = SynthTTS(AplaySink(cmd=fake), PhraseCache("a"))
    assert eng.speak("x", threading.Event())
    assert out.stat().st_size == 2205 * 2 * 2
    slow = _fake_bin(tmp_path, "slowplay", "sleep 30\n")
    eng2 = SynthTTS(AplaySink(cmd=slow), PhraseCache("b"))
    ev = threading.Event()
    t = threading.Thread(target=lambda: eng2.speak("x", ev)); t.start()
    time.sleep(0.3)
    t0 = time.monotonic(); ev.set(); eng2.stop(); t.join(5)
    assert not t.is_alive() and time.monotonic() - t0 < 2.0


def test_aplay_missing_binary_is_reported(tmp_path):
    eng = SynthTTS(AplaySink(cmd="definitely-not-installed"), PhraseCache("c"))
    with pytest.raises(TTSUnavailable):
        eng.speak("x", threading.Event())


# ------------------------------------------------------------------ espeak parsing (fake espeak-ng)
@pytest.mark.skipif(sys.platform == "win32", reason="shell script mock requires POSIX /bin/sh")
def test_espeak_parses_streamed_wav(tmp_path):
    import struct
    hdr = b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 22050, 44100, 2, 16) \
        + b"data" + struct.pack("<I", 0xFFFFFFFF)
    (tmp_path / "w.bin").write_bytes(hdr + b"\x05\x00" * 500)
    fake = _fake_bin(tmp_path, "espeak-ng", 'if [ "$1" = "--version" ]; then echo ok; exit 0; fi\ncat "%s"\n' % (tmp_path / "w.bin"))
    cfg = load_config(None, {"tts": {"cache_dir": str(tmp_path / "c")}})
    eng = EspeakTTS(cfg, WavDirSink(str(tmp_path / "o")), binary=fake)
    pcm, sr = eng.render("hello")
    assert sr == 22050 and len(pcm) == 1000


def test_make_tts_falls_back_when_voice_missing(tmp_path):
    cfg = load_config(None, {"tts": {"voice_model": str(tmp_path / "nope.onnx")}, "audio": {"sink": "dryrun"}})
    assert make_tts(cfg).name in ("espeak", "dryrun")
    with pytest.raises(TTSUnavailable):
        make_tts(cfg, fallback=False)


VOICE = os.environ.get("SMARTSIGHT_TEST_VOICE")


@pytest.mark.skipif(not VOICE, reason="set SMARTSIGHT_TEST_VOICE=/path/to/voice.onnx to test real Piper")
def test_real_piper_voice(tmp_path):
    cfg = load_config(None, {"tts": {"voice_model": VOICE, "cache_dir": str(tmp_path)}, "audio": {"sink": "dryrun"}})
    eng = make_tts(cfg, "piper", fallback=False)
    pcm, sr = eng.render("Stop, table in front.")
    assert sr >= 16000 and len(pcm) > sr          # more than half a second of audio


# ------------------------------------------------------------------ LLM layer
def test_clean_rejects_unsafe_or_partial_text():
    assert clean("There is a chair on your left.") == "There is a chair on your left."
    assert clean("**Sure!** A chair is close.") == "Sure! A chair is close."
    assert clean("It is safe to walk now.") is None
    assert clean("The door is 3 meters away.") is None
    assert clean("A chair is close. And then the") == "A chair is close."
    assert clean("") is None


def test_keywords():
    assert keeps_keywords("A chair on your left.", ["chair", "left"])
    assert not keeps_keywords("A chair ahead.", ["chair", "left"])


class FakeBackend(Backend):
    available = True

    def __init__(self, reply):
        self.reply, self.seen = reply, []

    def chat(self, system, user, max_tokens, timeout):
        self.seen.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _va(cfg, backend=None, tts=None):
    llm = LLM(cfg, backend=backend or FakeBackend(None))
    return VoiceAssistant(cfg, tts=tts or DryRunTTS(quiet=True), llm=llm)


def test_llm_answer_gets_scene_graph_and_is_used():
    cfg = load_config(None, {"log": {"path": os.path.join(tempfile.gettempdir(), "ss_t.jsonl")}})
    b = FakeBackend("There is a person close on your left.")
    va = _va(cfg, b)
    va.update([det("person", cx=0.2, bottom=0.95, w=0.15, h=0.4)], now=1.0)
    va.update([det("person", cx=0.2, bottom=0.95, w=0.15, h=0.4)], now=1.1)
    assert va.ask("who is next to me?", now=1.2) == "There is a person close on your left."
    assert '"class":"person"' in b.seen[0] and "on your left" in b.seen[0]


def test_llm_failure_falls_back_to_templates():
    cfg = load_config(None, {"log": {"path": "/tmp/ss_t.jsonl"}})
    va = _va(cfg, FakeBackend(TimeoutError("slow")))
    va.update([det("table", bottom=0.95, w=0.4, h=0.3)], now=1.0)
    va.update([det("table", bottom=0.95, w=0.4, h=0.3)], now=1.1)
    ans = va.ask("what is around me", now=1.2)
    assert "table" in ans.lower()


def test_describe_rewrite_must_keep_facts():
    cfg = load_config(None, {"log": {"path": "/tmp/ss_t.jsonl"}})
    va = _va(cfg, FakeBackend("A beautiful sunny day."))               # hallucinated: drops the facts
    for t in (1.0, 1.1):
        va.update([det("table", cx=0.2, bottom=0.95, w=0.15, h=0.3)], now=t)
    ans = va.ask("what do you see", now=1.2)
    assert "table" in ans and "sunny" not in ans


def test_reflex_intents_without_llm(cfg):
    va = _va(cfg)
    assert "stay alert" in va.ask("is the path clear?", now=1.0)
    for t in (1.0, 1.1):
        va.update([det("stairs_down", bottom=0.95, w=0.4, h=0.3)], now=t)
    assert "stairs going down" in va.ask("is there any stairs", now=1.2)
    assert va.ask("quiet", now=1.3).startswith("Okay") and va.arbiter.quiet
    assert va.ask("battery", now=1.4).startswith("I can't read")
    va.notify_battery(63)
    assert "63 percent" in va.ask("battery level", now=1.5)


def test_server_backend_against_local_http_server():
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = {"choices": [{"message": {"content": "Echo: " + body["messages"][1]["content"][:20] + "."}}]}
            data = json.dumps(reply).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cfg = load_config(None, {"llm": {"backend": "server", "server_url": "http://127.0.0.1:%d" % srv.server_port}})
    out = ServerBackend(cfg).chat("sys", "hello world", 20, 3)
    srv.shutdown()
    assert out is not None and out.startswith("Echo: hello world")


def test_make_backend_missing_model_degrades_to_template_only(tmp_path):
    cfg = load_config(None, {"llm": {"backend": "llama_cpp", "model_path": str(tmp_path / "none.gguf")}})
    assert LLM(cfg).available is False


# ------------------------------------------------------------------ end to end
@pytest.mark.parametrize("name,expected", [
    ("walk_to_table", ["Stop, table in front."]),
    ("stairs_down", ["Stop! Stairs going down in front."]),
    ("street", ["Stop! Car approaching ahead."]),
    ("crowd", ["Crowded area, 7 people around you."]),
])
def test_scenarios_produce_expected_warnings(name, expected):
    cfg = load_config(None, {"log": {"path": os.path.join(tempfile.gettempdir(), "ss_t.jsonl")}, "llm": {"backend": "none"}})
    va = _va(cfg, tts=FakeTTS(0.0))
    said = []
    for t, dets in SCENARIOS[name]():
        said += [u.text for u in va.update(dets, now=t)]
    for e in expected:
        assert any(e in s for s in said), said
    # no more than a handful of utterances per scenario: the delta filter keeps it quiet
    assert len(said) <= 8


def test_udp_source_roundtrip():
    cfg = load_config(None, {"log": {"path": os.path.join(tempfile.gettempdir(), "ss_t.jsonl")}, "alerts": {"confirm_frames": 1}})
    va = _va(cfg)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    src = UdpSource(va, port); src.start()
    msg = {"t": 1.0, "frame": [640, 640], "detections": [{"class": "chair", "conf": 0.9, "bbox": [100, 400, 300, 600]}]}
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(json.dumps(msg).encode(), ("127.0.0.1", port))
    time.sleep(0.4)
    src.stop()
    assert va.scene.current(now=1.0)[0].cls == "chair"
