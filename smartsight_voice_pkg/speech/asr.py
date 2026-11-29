"""Multilingual Speech Recognition (ASR) Layer.

Supports:
  1. Faster-Whisper local offline engine (when installed)
  2. Microphone streaming with energy VAD
  3. Simulated / text fallback for offline test verification
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

try:
    import sounddevice as sd
    HAS_SD = True
except Exception:
    HAS_SD = False

from .vad import EnergyVAD


@dataclass
class TranscriptionResult:
    text: str
    detected_language: str
    confidence: float
    duration_s: float


class ASREngine:
    name = "base"

    def transcribe_audio(self, audio_data: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        raise NotImplementedError

    def transcribe_text(self, text: str, lang: Optional[str] = None) -> TranscriptionResult:
        from assistant.intent_router import IntentRouter
        detected = lang or IntentRouter.identify_language(text)
        return TranscriptionResult(
            text=text,
            detected_language=detected,
            confidence=0.98,
            duration_s=0.01,
        )


class FasterWhisperASR(ASREngine):
    """Local offline multilingual Faster-Whisper engine."""
    name = "faster_whisper"

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe_audio(self, audio_data: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        t0 = time.perf_counter()
        with self._lock:
            model = self._load_model()
            # Whisper expects float32 normalized between -1.0 and 1.0
            if audio_data.dtype == np.int16:
                float_audio = audio_data.astype(np.float32) / 32768.0
            else:
                float_audio = audio_data.astype(np.float32)

            segments, info = model.transcribe(
                float_audio,
                beam_size=1,
                language=None,  # Auto-detect language
                task="transcribe",
            )
            text = " ".join([seg.text for seg in segments]).strip()
            dur = time.perf_counter() - t0

            # Map whisper language codes
            lang = info.language
            if lang not in ("en", "hi", "mr"):
                lang = "en"

            return TranscriptionResult(
                text=text,
                detected_language=lang,
                confidence=info.language_probability,
                duration_s=dur,
            )


class SimulatedASR(ASREngine):
    """Mock ASR engine for scripted testing of English, Hindi, and Marathi."""
    name = "simulated"

    def __init__(self):
        self.history = []

    def transcribe_audio(self, audio_data: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        # Default prompt if raw audio provided without text
        return TranscriptionResult(
            text="what is in front of me",
            detected_language="en",
            confidence=0.99,
            duration_s=0.05,
        )


def make_asr_engine(config: dict) -> ASREngine:
    engine_name = config.get("speech", {}).get("asr_engine", "auto")
    if engine_name == "faster_whisper":
        try:
            cfg = config.get("speech", {})
            return FasterWhisperASR(
                model_size=cfg.get("asr_model_size", "base"),
                device=cfg.get("asr_device", "cpu"),
                compute_type=cfg.get("asr_compute_type", "int8"),
            )
        except Exception:
            return SimulatedASR()
    return SimulatedASR()

