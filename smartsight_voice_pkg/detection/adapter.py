"""Detection adapter: Normalizes raw inputs and calculates spatial zones."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from multilingual.vocab import ClassInfo, get_class_info
from multilingual.phrasebook import POS_LEFT, POS_CENTER, POS_RIGHT
from .schema import BoundingBox, DetectionEvent, RawDetection


@dataclass
class ProcessedObject:
    class_name: str
    class_info: ClassInfo
    confidence: float
    bbox: BoundingBox
    position_zone: int          # -1 = left, 0 = center/front, 1 = right
    proximity_tier: str         # "immediate", "near", "medium", "far"
    is_immediate: bool
    track_id: Optional[int] = None
    distance_m: Optional[float] = None
    approaching: Optional[bool] = None
    timestamp: float = 0.0

    @property
    def is_danger(self) -> bool:
        return self.class_info.is_danger

    @property
    def is_ignored(self) -> bool:
        return self.class_info.is_ignored_by_default


class DetectionAdapter:
    def __init__(
        self,
        left_boundary: float = 0.38,
        right_boundary: float = 0.62,
        immediate_area: float = 0.35,
        near_area: float = 0.18,
        medium_area: float = 0.08,
    ):
        self.left_boundary = left_boundary
        self.right_boundary = right_boundary
        self.immediate_area = immediate_area
        self.near_area = near_area
        self.medium_area = medium_area

    def calculate_zone(self, box: BoundingBox) -> int:
        """Categorize box center into left (-1), center (0), or right (+1)."""
        # If an object covers the majority of the frame width, treat as center
        if box.x1 < 0.35 and box.x2 > 0.65:
            return POS_CENTER
        cx = box.cx
        if cx < self.left_boundary:
            return POS_LEFT
        if cx > self.right_boundary:
            return POS_RIGHT
        return POS_CENTER

    def calculate_proximity(self, box: BoundingBox, dist_m: Optional[float] = None) -> str:
        """Estimate relative proximity tier."""
        if dist_m is not None:
            if dist_m <= 1.0:
                return "immediate"
            if dist_m <= 2.2:
                return "near"
            if dist_m <= 4.0:
                return "medium"
            return "far"

        area = box.area
        bottom = box.y2

        if area >= self.immediate_area or bottom >= 0.96:
            return "immediate"
        if area >= self.near_area or bottom >= 0.82:
            return "near"
        if area >= self.medium_area or bottom >= 0.65:
            return "medium"
        return "far"

    def process_detection(self, det: RawDetection, timestamp: Optional[float] = None) -> ProcessedObject:
        ts = timestamp if timestamp is not None else time.time()
        info = get_class_info(det.class_name)
        zone = self.calculate_zone(det.bbox)
        tier = self.calculate_proximity(det.bbox, det.distance_m)

        return ProcessedObject(
            class_name=info.name,
            class_info=info,
            confidence=det.confidence,
            bbox=det.bbox,
            position_zone=zone,
            proximity_tier=tier,
            is_immediate=(tier == "immediate"),
            track_id=det.track_id,
            distance_m=det.distance_m,
            approaching=det.approaching,
            timestamp=ts,
        )

    def process_event(self, event: DetectionEvent) -> List[ProcessedObject]:
        return [self.process_detection(d, event.timestamp) for d in event.detections]

