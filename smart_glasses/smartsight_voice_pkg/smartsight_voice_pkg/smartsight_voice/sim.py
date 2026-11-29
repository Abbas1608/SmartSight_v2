"""Built-in simulated 'ML model output' so you can hear/see the assistant without the glasses.

Each scenario is a list of (t_seconds, [detection dicts]) frames at 10 FPS. bbox = normalised x1,y1,x2,y2.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

Frame = Tuple[float, List[Dict[str, Any]]]
FPS = 10


def _box(cx: float, bottom: float, w: float, h: float):
    return [max(0, cx - w / 2), max(0, bottom - h), min(1, cx + w / 2), min(1, bottom)]


def walk_to_table() -> List[Frame]:
    frames = []
    for i in range(0, 60):
        t = i / FPS
        s = 0.12 + t * 0.13                       # table grows as the user walks closer
        frames.append((t, [{"class": "dining table", "conf": 0.86, "track_id": 1,
                            "bbox": _box(0.5, min(1.0, 0.55 + t * 0.09), s * 1.6, s)}]))
    return frames


def stairs_down() -> List[Frame]:
    frames = []
    for i in range(0, 70):
        t = i / FPS
        s = 0.10 + t * 0.07
        dets = [{"class": "stairs_down", "conf": 0.81, "track_id": 2, "bbox": _box(0.52, min(1.0, 0.60 + t * 0.06), s * 1.8, s)}]
        if t >= 3.0:
            dets.append({"class": "person", "conf": 0.9, "track_id": 3, "bbox": _box(0.18, 0.95, 0.14, 0.45)})
        frames.append((t, dets))
    return frames


def street() -> List[Frame]:
    frames = []
    for i in range(0, 80):
        t = i / FPS
        dets = [{"class": "pothole", "conf": 0.7, "track_id": 4, "bbox": _box(0.40, min(1.0, 0.7 + t * 0.04), 0.18, 0.08 + t * 0.01)}]
        if t >= 1.0:   # a car closes in from the right
            k = t - 1.0
            dets.append({"class": "car", "conf": 0.92, "track_id": 5, "approaching": True,
                         "bbox": _box(0.92 - k * 0.05, min(1.0, 0.55 + k * 0.07), 0.12 + k * 0.05, 0.10 + k * 0.04)})
        frames.append((t, dets))
    return frames


def crowd() -> List[Frame]:
    frames = []
    for i in range(0, 40):
        t = i / FPS
        dets = [{"class": "person", "conf": 0.85, "track_id": 10 + j,
                 "bbox": _box(0.1 + 0.13 * j, 0.7 + (j % 3) * 0.05, 0.08, 0.25)} for j in range(7)]
        frames.append((t, dets))
    return frames


SCENARIOS = {"walk_to_table": walk_to_table, "stairs_down": stairs_down, "street": street, "crowd": crowd}
