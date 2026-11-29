"""Lightweight energy-based Voice Activity Detection (VAD)."""
from __future__ import annotations

import math
import numpy as np


class EnergyVAD:
    def __init__(
        self,
        energy_threshold: float = 0.015,
        silence_timeout_s: float = 0.8,
        min_speech_duration_s: float = 0.3,
        sample_rate: int = 16000,
    ):
        self.energy_threshold = energy_threshold
        self.silence_timeout_s = silence_timeout_s
        self.min_speech_duration_s = min_speech_duration_s
        self.sample_rate = sample_rate

    def calculate_rms(self, audio_chunk: np.ndarray) -> float:
        """Calculate Root Mean Square energy of audio buffer."""
        if len(audio_chunk) == 0:
            return 0.0
        float_data = audio_chunk.astype(np.float32)
        if np.max(np.abs(float_data)) > 1.0:
            float_data = float_data / 32768.0
        return float(np.sqrt(np.mean(float_data ** 2)))

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        return self.calculate_rms(audio_chunk) >= self.energy_threshold

