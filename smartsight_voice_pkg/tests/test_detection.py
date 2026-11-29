"""Tests for Detection Schema, Validation, Adapter, and Spatial Calculation."""
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from detection.schema import BoundingBox, DetectionEvent, RawDetection, validate_detection_dict
from detection.adapter import DetectionAdapter
from multilingual.phrasebook import POS_CENTER, POS_LEFT, POS_RIGHT


def test_bounding_box_geometry():
    box = BoundingBox(0.1, 0.2, 0.5, 0.8)
    assert box.cx == pytest.approx(0.3)
    assert box.cy == pytest.approx(0.5)
    assert box.width == pytest.approx(0.4)
    assert box.height == pytest.approx(0.6)
    assert box.area == pytest.approx(0.24)


def test_validation_and_normalization():
    # Valid dict
    ok, err = validate_detection_dict({"detections": []})
    assert ok is True
    assert err is None

    # Invalid dict
    ok, err = validate_detection_dict("not-a-dict")
    assert ok is False

    # Pixel coordinate auto-normalization
    raw = RawDetection.from_dict({
        "class": "table",
        "conf": 0.85,
        "bbox": [100, 200, 500, 600],
    }, frame_width=1000, frame_height=1000)

    assert raw.bbox.x1 == pytest.approx(0.1)
    assert raw.bbox.y1 == pytest.approx(0.2)
    assert raw.bbox.x2 == pytest.approx(0.5)
    assert raw.bbox.y2 == pytest.approx(0.6)


def test_spatial_zone_calculation():
    adapter = DetectionAdapter(left_boundary=0.38, right_boundary=0.62)

    # Center box
    box_c = BoundingBox(0.40, 0.20, 0.60, 0.80)
    assert adapter.calculate_zone(box_c) == POS_CENTER

    # Left box
    box_l = BoundingBox(0.05, 0.20, 0.30, 0.80)
    assert adapter.calculate_zone(box_l) == POS_LEFT

    # Right box
    box_r = BoundingBox(0.70, 0.20, 0.95, 0.80)
    assert adapter.calculate_zone(box_r) == POS_RIGHT

    # Wide box covering center
    box_wide = BoundingBox(0.20, 0.20, 0.80, 0.80)
    assert adapter.calculate_zone(box_wide) == POS_CENTER


def test_proximity_tiers():
    adapter = DetectionAdapter()

    # Immediate
    box_imm = BoundingBox(0.1, 0.1, 0.9, 0.98)
    assert adapter.calculate_proximity(box_imm) == "immediate"

    # Far
    box_far = BoundingBox(0.45, 0.10, 0.55, 0.25)
    assert adapter.calculate_proximity(box_far) == "far"

    # Explicit distance override
    assert adapter.calculate_proximity(box_far, dist_m=0.8) == "immediate"
    assert adapter.calculate_proximity(box_imm, dist_m=8.5) == "far"

