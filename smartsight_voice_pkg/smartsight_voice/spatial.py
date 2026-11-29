"""Turn a normalised bounding box into 'where' (direction) and 'how close' (tier)."""
from __future__ import annotations

from typing import Any, Dict

from .models import Detection, Prox, SceneObject
from .vocab import canonical, info_for

DIRECTION_WORDS = {-2: "left", -1: "slightly left", 0: "ahead", 1: "slightly right", 2: "right"}
CLOCK = {-2: 10, -1: 11, 0: 12, 1: 1, 2: 2}


def direction_of(det: Detection, cam: Dict[str, Any]) -> int:
    """-2..2. A wide object that covers the centre of the frame is always 'ahead'."""
    if det.x1 < 0.42 and det.x2 > 0.58:
        return 0
    angle = (det.cx - 0.5) * float(cam["hfov_deg"])
    a = abs(angle)
    if a < cam["ahead_deg"]:
        return 0
    side = 1 if angle > 0 else -1
    return side * (1 if a < cam["slight_deg"] else 2)


def proximity_of(det: Detection, thin: bool, p: Dict[str, Any]) -> Prox:
    """Tier from distance_m when the detector supplies it, otherwise from box geometry.

    Geometry notes (camera tilted 6-8 deg down at eye height): anything closer than ~3 m has its
    ground-contact point below the frame, so bottom-edge alone saturates. Size cues take over.
    These numbers are a starting point - calibrate them (see README 'Calibrating closeness').
    """
    if det.distance_m is not None:
        d = det.distance_m
        if d < p["imm_m"]:
            return Prox.IMMEDIATE
        if d < p["near_m"]:
            return Prox.NEAR
        if d < p["med_m"]:
            return Prox.MEDIUM
        return Prox.FAR
    area, bottom, h = det.area, det.y2, det.height
    if area >= p["imm_area"] or (bottom >= p["imm_bottom"] and area >= p["imm_bottom_area"]) \
            or (thin and bottom >= p["imm_bottom"] and h >= p["imm_bottom_height"]):
        return Prox.IMMEDIATE
    if area >= p["near_area"] or bottom >= p["near_bottom"] or (thin and h >= 0.35):
        return Prox.NEAR
    if area >= p["med_area"] or bottom >= p["med_bottom"] or (thin and h >= 0.2):
        return Prox.MEDIUM
    return Prox.FAR


def analyze(det: Detection, cfg: Dict[str, Any]) -> SceneObject:
    key = canonical(det.cls)
    info = info_for(det.cls)
    return SceneObject(
        cls=key,
        info=info,
        conf=det.conf,
        direction=direction_of(det, cfg["camera"]),
        prox=proximity_of(det, info.thin, cfg["proximity"]),
        approaching=bool(det.approaching) and info.moving,
        track_id=det.track_id,
        bbox=det.bbox,
    )
