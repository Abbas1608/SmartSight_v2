"""Tests for Audio Priority Queue, Preemption, and Non-overlapping Audio."""
import os
import sys
import threading
import time
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from speech.audio_manager import AudioManager, P0_HAZARD, P1_OBSTACLE, P2_ASSISTANT, P3_INFO


class MockTTS:
    def __init__(self, duration_s: float = 0.2):
        self.duration_s = duration_s
        self.spoken = []
        self.interrupted = []
        self._cancel_event = None

    def speak(self, text: str, lang: str = "en", cancel_event: threading.Event = None) -> bool:
        self._cancel_event = cancel_event
        end = time.time() + self.duration_s
        while time.time() < end:
            if cancel_event and cancel_event.is_set():
                self.interrupted.append(text)
                return False
            time.sleep(0.01)
        self.spoken.append(text)
        return True

    def stop(self) -> None:
        if self._cancel_event:
            self._cancel_event.set()


def test_priority_preemption():
    tts = MockTTS(duration_s=0.3)
    mgr = AudioManager(tts)
    mgr.start()

    try:
        # Start speaking a low-priority conversational answer (P2)
        mgr.speak("I am describing a very long scene to you right now", priority=P2_ASSISTANT)
        time.sleep(0.05)  # Wait for speech to start

        # Critical hazard arrives: P0 danger!
        mgr.speak("Stop! Stairs going down ahead.", priority=P0_HAZARD)

        # Wait for all audio to complete
        assert mgr.wait_idle(timeout_s=2.0) is True

        # P0 hazard should have been spoken completely
        assert "Stop! Stairs going down ahead." in tts.spoken

        # P2 was interrupted, but re-queued and spoken after P0!
        assert len(tts.spoken) == 2
        assert "Stop! Stairs going down ahead." == tts.spoken[0]
        assert "I am describing a very long scene to you right now" == tts.spoken[1]
    finally:
        mgr.stop()


def test_barge_in_interruption():
    tts = MockTTS(duration_s=0.5)
    mgr = AudioManager(tts)
    mgr.start()

    try:
        # User is talking or pressed PTT -> interrupt P2+
        mgr.speak("This is an assistant response that should be interrupted", priority=P2_ASSISTANT)
        time.sleep(0.05)
        mgr.interrupt()  # Barge-in

        mgr.wait_idle(timeout_s=1.0)
        # Should have interrupted the utterance
        assert "This is an assistant response that should be interrupted" in tts.interrupted
    finally:
        mgr.stop()

