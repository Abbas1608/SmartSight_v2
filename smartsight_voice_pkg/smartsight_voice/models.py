"""Plain data classes shared by every module."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, Optional, Sequence, Tuple

# Audio priorities (lower number = more urgent). Mirrors the arbiter in SmarSight_V2.pdf.
P0 = 0  # critical: drop-offs, open manholes, vehicles
P1 = 1  # navigation: obstacles, system warnings
P2 = 2  # assistant (Dexter) answers
P3 = 3  # OCR read-outs / long info


class Prox(IntEnum):
    """Relative proximity tier. We deliberately do NOT speak metres (see PDF, trap #4)."""
    IMMEDIATE = 0
    NEAR = 1
    MEDIUM = 2
    FAR = 3


@dataclass
class ClassInfo:
    name: str                       # how it is spoken, e.g. "stairs going down"
    severity: int = 1               # 0 critical hazard, 1 obstacle, 2 information
    plural: Optional[str] = None    # spoken plural; None -> name + "s"
    moving: bool = False            # can approach the user (vehicle, person, animal)
    category: str = "object"        # drop | vehicle | person | animal | static | info
    alt: Optional[str] = None       # alternative short wording, e.g. "downstairs"
    thin: bool = False              # tall/thin things (poles) - proximity uses height
    min_conf: Optional[float] = None


@dataclass
class Detection:
    """One ML detection. bbox is NORMALISED (x1, y1, x2, y2) in 0..1 of the frame."""
    cls: str
    conf: float
    bbox: Tuple[float, float, float, float]
    track_id: Optional[int] = None
    distance_m: Optional[float] = None   # optional: from depth / ToF. Never spoken, only used for tiers.
    approaching: Optional[bool] = None   # optional: from tracker (bbox growing / closing speed)

    @property
    def x1(self) -> float: return self.bbox[0]
    @property
    def y1(self) -> float: return self.bbox[1]
    @property
    def x2(self) -> float: return self.bbox[2]
    @property
    def y2(self) -> float: return self.bbox[3]
    @property
    def cx(self) -> float: return (self.x1 + self.x2) / 2.0
    @property
    def height(self) -> float: return max(0.0, self.y2 - self.y1)
    @property
    def area(self) -> float: return max(0.0, self.x2 - self.x1) * self.height

    @classmethod
    def from_dict(cls, d: Dict[str, Any], frame_size: Optional[Sequence[float]] = None) -> "Detection":
        name = d.get("class") or d.get("cls") or d.get("label") or d.get("name")
        if not name:
            raise ValueError("detection has no class name: %r" % (d,))
        raw = d.get("bbox") or d.get("bbox_px") or d.get("xyxy")
        if raw is None or len(raw) != 4:
            raise ValueError("detection has no bbox: %r" % (d,))
        x1, y1, x2, y2 = [float(v) for v in raw]
        if max(x1, y1, x2, y2) > 1.5:          # looks like pixels
            if not frame_size:
                raise ValueError("pixel bbox needs frame_size=[w, h]")
            w, h = float(frame_size[0]), float(frame_size[1])
            x1, x2, y1, y2 = x1 / w, x2 / w, y1 / h, y2 / h
        clamp = lambda v: min(1.0, max(0.0, v))
        box = (clamp(min(x1, x2)), clamp(min(y1, y2)), clamp(max(x1, x2)), clamp(max(y1, y2)))
        tid = d.get("track_id", d.get("id"))
        return cls(
            cls=str(name),
            conf=float(d.get("conf", d.get("score", 1.0))),
            bbox=box,
            track_id=int(tid) if tid is not None else None,
            distance_m=(float(d["distance_m"]) if d.get("distance_m") is not None else None),
            approaching=d.get("approaching"),
        )


@dataclass
class SceneObject:
    """A detection after spatial analysis: where it is (direction) and how close (prox)."""
    cls: str                  # canonical class key
    info: ClassInfo
    conf: float
    direction: int            # -2 left, -1 slightly left, 0 ahead, 1 slightly right, 2 right
    prox: Prox
    approaching: bool
    track_id: Optional[int] = None
    bbox: Tuple[float, float, float, float] = (0, 0, 0, 0)


@dataclass
class Alert:
    obj: SceneObject
    reason: str = "new"      # new | closer | moved | reminder
    count: int = 1


@dataclass
class Utterance:
    text: str
    priority: int = P1
    tag: str = ""
    ttl: float = 3.0                 # drop if it waited longer than this (stale warnings are harmful)
    created: float = field(default_factory=time.monotonic)
    chatty: bool = False             # silenced by "quiet mode"
    retries: int = 1                 # re-queue this many times if pre-empted by a more urgent one
    meta: Dict[str, Any] = field(default_factory=dict)
