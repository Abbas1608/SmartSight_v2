"""Tests for SceneMemory buffer, freshness tracking, and delta filtering."""
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from detection.schema import BoundingBox, RawDetection
from detection.adapter import DetectionAdapter
from detection.scene_memory import SceneMemory


def test_scene_freshness_window():
    mem = SceneMemory(freshness_window_s=2.0)
    adapter = DetectionAdapter()

    # Initial state is not fresh
    assert mem.is_fresh(now=10.0) is False

    # Ingest detection at t=10.0
    det = adapter.process_detection(RawDetection("table", 0.90, BoundingBox(0.3, 0.3, 0.7, 0.7)), timestamp=10.0)
    mem.update([det], now=10.0)

    # Fresh within window
    assert mem.is_fresh(now=11.5) is True

    # Stale past window
    assert mem.is_fresh(now=13.0) is False
    assert len(mem.get_current_objects(now=13.0)) == 0


def test_delta_filter_confirmation_and_suppression():
    mem = SceneMemory(confirm_frames=2, duplicate_cooldown_s=5.0)
    adapter = DetectionAdapter()
    det = adapter.process_detection(RawDetection("chair", 0.90, BoundingBox(0.4, 0.4, 0.6, 0.6)), timestamp=1.0)

    # Frame 1: Seen once, confirm_frames=2 -> Not announced yet
    alerts1 = mem.update([det], now=1.0)
    assert len(alerts1) == 0

    # Frame 2: Confirmed -> Alert triggered ("new")
    alerts2 = mem.update([det], now=1.1)
    assert len(alerts2) == 1
    assert alerts2[0].reason == "new"
    assert alerts2[0].obj.class_name == "chair"

    # Frame 3: Same position, unchanged -> Suppressed
    alerts3 = mem.update([det], now=1.2)
    assert len(alerts3) == 0


def test_danger_class_prioritization():
    mem = SceneMemory(confirm_frames=1)
    adapter = DetectionAdapter()

    det_table = adapter.process_detection(RawDetection("table", 0.85, BoundingBox(0.1, 0.4, 0.3, 0.7)), timestamp=1.0)
    det_stairs = adapter.process_detection(RawDetection("downstairs", 0.95, BoundingBox(0.4, 0.4, 0.6, 0.98)), timestamp=1.0)

    alerts = mem.update([det_table, det_stairs], now=1.0)
    # Downstairs is a danger class -> P0, Table is obstacle -> P1
    assert len(alerts) == 2
    assert alerts[0].obj.class_name == "downstairs"
    assert alerts[0].priority == 0
    assert alerts[1].obj.class_name == "table"
    assert alerts[1].priority == 1

