"""Pre-generated multilingual audio cache for sub-millisecond alert retrieval."""
from __future__ import annotations

import hashlib
import os
import threading
from typing import Dict, Optional, Tuple
import numpy as np


def get_cache_key(text: str, lang: str = "en", voice_id: str = "default") -> str:
    """Generate SHA-1 hash key for utterance text and language."""
    raw = f"{lang}::{voice_id}::{text.strip().lower()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


class AudioCache:
    def __init__(self, cache_dir: str = "assets/audio_cache", in_memory: bool = True):
        self.cache_dir = cache_dir
        self.in_memory = in_memory
        self._lock = threading.Lock()
        # In-memory dictionary: key -> (pcm_bytes, sample_rate)
        self._ram_cache: Dict[str, Tuple[bytes, int]] = {}
        self.hits = 0
        self.misses = 0
        os.makedirs(self.cache_dir, exist_ok=True)
        if self.in_memory:
            self.warm_up_cache()

    def warm_up_cache(self) -> int:
        """Preload all disk-cached WAV files into RAM for instantaneous zero-disk playback."""
        loaded = 0
        with self._lock:
            for fname in os.listdir(self.cache_dir):
                if fname.endswith(".wav"):
                    key = os.path.splitext(fname)[0]
                    path = os.path.join(self.cache_dir, fname)
                    try:
                        import wave
                        with wave.open(path, "rb") as w:
                            sr = w.getframerate()
                            data = w.readframes(w.getnframes())
                            self._ram_cache[key] = (data, sr)
                            loaded += 1
                    except Exception:
                        pass
        return loaded

    def get(self, text: str, lang: str = "en") -> Optional[Tuple[bytes, int]]:
        """Look up audio in RAM, then fall back to disk."""
        key = get_cache_key(text, lang)
        with self._lock:
            if key in self._ram_cache:
                pcm, sr = self._ram_cache[key]
                if len(pcm) > 0:
                    self.hits += 1
                    return pcm, sr

        disk_path = os.path.join(self.cache_dir, f"{key}.wav")
        if os.path.exists(disk_path):
            try:
                import wave
                with wave.open(disk_path, "rb") as w:
                    sr = w.getframerate()
                    data = w.readframes(w.getnframes())
                    if len(data) > 0:
                        with self._lock:
                            self._ram_cache[key] = (data, sr)
                            self.hits += 1
                        return data, sr
            except Exception:
                pass

        with self._lock:
            self.misses += 1
        return None

    def put(self, text: str, pcm_bytes: bytes, sample_rate: int, lang: str = "en") -> str:
        """Store audio into both RAM and disk cache."""
        key = get_cache_key(text, lang)
        with self._lock:
            self._ram_cache[key] = (pcm_bytes, sample_rate)

        disk_path = os.path.join(self.cache_dir, f"{key}.wav")
        try:
            import wave
            with wave.open(disk_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sample_rate)
                w.writeframes(pcm_bytes)
        except Exception:
            pass
        return key

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

