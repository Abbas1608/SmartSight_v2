import os
import sys
import tempfile
import threading
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from smartsight_voice.config import load_config  # noqa: E402
from smartsight_voice.models import Detection  # noqa: E402


@pytest.fixture
def cfg():
    test_log = os.path.join(tempfile.gettempdir(), "smartsight_test_events.jsonl")
    c = load_config(None, {"log": {"path": test_log}, "llm": {"backend": "none"},
                           "alerts": {"confirm_frames": 1}})
    return c


def det(cls, cx=0.5, bottom=0.8, w=0.2, h=0.2, conf=0.9, tid=None, approaching=None, dist=None):
    return Detection(cls, conf, (max(0, cx - w / 2), max(0, bottom - h), min(1, cx + w / 2), min(1, bottom)),
                     track_id=tid, approaching=approaching, distance_m=dist)


class FakeTTS:
    """Blocks for `dur` seconds per utterance, honours the cancel event, records what happened."""
    name = "fake"

    def __init__(self, dur=0.3):
        self.dur = dur
        self.events = []       # (text, 'done'|'cancelled')
        self.started = []
        self._cancel = None
        self.stops = 0

    def speak(self, text, cancel):
        self._cancel = cancel
        self.started.append(text)
        end = time.monotonic() + self.dur
        while time.monotonic() < end:
            if cancel.is_set():
                self.events.append((text, "cancelled"))
                return False
            time.sleep(0.005)
        self.events.append((text, "done"))
        return True

    def stop(self):
        self.stops += 1
