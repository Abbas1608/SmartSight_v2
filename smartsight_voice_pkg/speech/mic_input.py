"""Microphone voice input for Smart Sight REPL.

Uses the `SpeechRecognition` library with the built-in Windows microphone.
Works OFFLINE with Google's recogniser (requires a one-time internet call per
utterance) OR can be configured to use Whisper locally.

How it works:
  1. User presses Enter (empty line) inside the REPL.
  2. MicInput.listen() is called.
  3. A 5-second window is opened on the default microphone.
  4. Ambient noise is calibrated for the first 0.5 s.
  5. Speech is captured until silence is detected.
  6. Audio is sent to Google Speech API (online) or Whisper (offline).
  7. The transcribed text string is returned.
  8. The REPL feeds that string into va.ask() exactly as if it was typed.
"""
from __future__ import annotations

import sys
from typing import Any

# Check required libraries
try:
    import speech_recognition as sr
    HAS_SR = True
except ImportError:
    HAS_SR = False

try:
    import pyaudio  # noqa: F401 – just checking it's present
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False


class MicInput:
    """Records a single utterance from the default microphone and returns text."""

    def __init__(
        self,
        language: str = "en",
        timeout_s: float = 5.0,
        phrase_time_limit_s: float = 10.0,
    ):
        self.timeout_s = timeout_s
        self.phrase_time_limit_s = phrase_time_limit_s
        self._recogniser = sr.Recognizer() if HAS_SR else None

    @staticmethod
    def is_available() -> bool:
        """Return True only if both SpeechRecognition AND PyAudio are installed."""
        return HAS_SR and HAS_PYAUDIO

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------
    def listen(
        self,
        lang_code: str = "en",
        prompt: bool = True,
        timeout_s: float | None = None,
        phrase_time_limit_s: float | None = None,
    ) -> str | None:
        """Open the microphone, record one utterance, return transcribed text.

        Args:
            lang_code: Active language – 'en', 'hi', or 'mr'.
                       Maps to the BCP-47 tag used by the Google API.
            prompt: Whether to print 'Listening...' status indicators.
            timeout_s: Custom seconds to wait for speech start before timing out.
            phrase_time_limit_s: Max length of utterance.
        Returns:
            Transcribed text string, or None on failure / silence.
        """
        if not self.is_available():
            print(
                "[Voice Input] ❌  SpeechRecognition or PyAudio not installed.\n"
                "   Run:  pip install SpeechRecognition pyaudio",
                file=sys.stderr,
            )
            return None

        # Map internal lang codes → BCP-47 tags understood by Google ASR
        bcp47_map = {
            "en": "en-IN",   # English (India accent)
            "hi": "hi-IN",   # Hindi (India)
            "mr": "mr-IN",   # Marathi (India)
        }
        bcp47 = bcp47_map.get(lang_code, "en-IN")

        t_out = timeout_s if timeout_s is not None else self.timeout_s
        p_limit = phrase_time_limit_s if phrase_time_limit_s is not None else self.phrase_time_limit_s

        recogniser = self._recogniser
        try:
            with sr.Microphone(sample_rate=16000) as mic:
                if prompt:
                    print(f"\n🎙  Listening… (speak now, up to {p_limit:.0f}s)", flush=True)
                recogniser.adjust_for_ambient_noise(mic, duration=0.4)
                audio = recogniser.listen(
                    mic,
                    timeout=t_out,
                    phrase_time_limit=p_limit,
                )
        except sr.WaitTimeoutError:
            if prompt:
                print("⏱  No speech detected within the timeout window.", flush=True)
            return None
        except OSError as exc:
            print(f"[Voice Input] ❌  Microphone error: {exc}", file=sys.stderr)
            return None

        # Transcribe -------------------------------------------------------
        if prompt:
            print("🔄  Transcribing…", flush=True)
        try:
            text = recogniser.recognize_google(audio, language=bcp47)
            if prompt:
                print(f"✅  You said: \"{text}\"", flush=True)
            return text
        except sr.UnknownValueError:
            if prompt:
                print("❓  Could not understand speech. Please try again.", flush=True)
            return None
        except sr.RequestError as exc:
            print(
                f"[Voice Input] ⚠️  Google Speech API error: {exc}\n"
                "   Tip: Check your internet connection, or type your query instead.",
                file=sys.stderr,
            )
            return None

    def listen_for_wakeword(
        self,
        wake_detector,
        lang_code: str = "en",
        stop_event: Any = None,
    ) -> tuple[bool, str]:
        """Continuous listener for 'Hey Smart Sight'.

        Returns:
            (wake_detected: bool, query_text: str)
            - If user said 'Hey Smart Sight what is in front of me':
              returns (True, 'what is in front of me')
            - If user said 'Hey Smart Sight':
              returns (True, '')
            - If no wake word or silence:
              returns (False, '')
        """
        if not self.is_available():
            return False, ""

        # Short timeout (2-3s) so it keeps looping and checking stop_event
        text = self.listen(
            lang_code=lang_code,
            prompt=False,
            timeout_s=3.0,
            phrase_time_limit_s=6.0,
        )

        if not text:
            return False, ""

        if wake_detector.check_text(text):
            query = wake_detector.strip_wake_word(text)
            return True, query

        return False, text

