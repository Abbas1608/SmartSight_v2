"""Standardized detection event schema and validation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from multilingual.vocab import normalize_class_name


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class RawDetection:
    class_name: str
    confidence: float
    bbox: BoundingBox
    track_id: Optional[int] = None
    distance_m: Optional[float] = None
    approaching: Optional[bool] = None

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        frame_width: Optional[float] = None,
        frame_height: Optional[float] = None,
    ) -> "RawDetection":
        raw_name = data.get("class_name") or data.get("class") or data.get("name") or "table"
        class_name = normalize_class_name(str(raw_name))

        conf = float(data.get("confidence", data.get("conf", 1.0)))
        conf = max(0.0, min(1.0, conf))

        # Extract bbox
        raw_box = data.get("bbox_xyxy") or data.get("bbox") or data.get("xyxy")
        if raw_box is None and "bounding_box" in data:
            bb = data["bounding_box"]
            x = bb.get("x", 0)
            y = bb.get("y", 0)
            w = bb.get("width", 0)
            h = bb.get("height", 0)
            raw_box = [x, y, x + w, y + h]
        elif raw_box is None:
            raw_box = [0.3, 0.3, 0.7, 0.7]

        x1, y1, x2, y2 = [float(v) for v in raw_box]

        # Normalization if pixels provided
        if max(x1, y1, x2, y2) > 1.5:
            fw = float(frame_width) if frame_width else 640.0
            fh = float(frame_height) if frame_height else 640.0
            x1, x2 = x1 / fw, x2 / fw
            y1, y2 = y1 / fh, y2 / fh

        clamp = lambda v: min(1.0, max(0.0, v))
        box = BoundingBox(
            x1=clamp(min(x1, x2)),
            y1=clamp(min(y1, y2)),
            x2=clamp(max(x1, x2)),
            y2=clamp(max(y1, y2)),
        )

        tid = data.get("track_id", data.get("id"))
        dist = data.get("distance_m", data.get("distance"))

        return cls(
            class_name=class_name,
            confidence=conf,
            bbox=box,
            track_id=int(tid) if tid is not None else None,
            distance_m=float(dist) if dist is not None else None,
            approaching=data.get("approaching"),
        )


@dataclass
class DetectionEvent:
    schema_version: str = "1.0"
    source: str = "simulated"           # "simulated" or "model_output"
    timestamp: float = field(default_factory=time.time)
    frame_id: int = 0
    frame_width: int = 640
    frame_height: int = 640
    detections: List[RawDetection] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DetectionEvent":
        ver = str(d.get("schema_version", "1.0"))
        src = str(d.get("source", "simulated"))
        ts = float(d.get("timestamp", time.time()))
        fid = int(d.get("frame_id", 0))
        fw = int(d.get("frame_width", d.get("frame_size", [640, 640])[0]))
        fh = int(d.get("frame_height", d.get("frame_size", [640, 640])[1]))

        raw_dets = d.get("detections", [])
        dets = [RawDetection.from_dict(item, fw, fh) for item in raw_dets]

        return cls(
            schema_version=ver,
            source=src,
            timestamp=ts,
            frame_id=fid,
            frame_width=fw,
            frame_height=fh,
            detections=dets,
        )


def validate_detection_dict(d: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Validate incoming payload against schema."""
    if not isinstance(d, dict):
        return False, "Payload must be a dictionary"
    if "detections" in d and not isinstance(d["detections"], list):
        return False, "'detections' field must be a list"
    return True, None

