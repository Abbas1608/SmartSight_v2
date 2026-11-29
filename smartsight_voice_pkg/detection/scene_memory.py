"""Scene memory buffer with delta filtering and detection freshness tracking."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from .adapter import ProcessedObject


@dataclass
class TrackState:
    key: str
    class_name: str
    frames_seen: int = 1
    first_seen: float = 0.0
    last_seen: float = 0.0
    last_spoken_t: float = -1e9
    spoken_zone: int = 0
    spoken_tier: str = "far"
    is_spoken: bool = False


@dataclass
class SceneAlert:
    obj: ProcessedObject
    reason: str                 # "new", "closer", "moved", "reminder"
    priority: int = 1           # 0 = P0 Danger, 1 = P1 Obstacle


class SceneMemory:
    def __init__(
        self,
        freshness_window_s: float = 4.0,
        duplicate_cooldown_s: float = 5.0,
        immediate_reminder_s: float = 3.0,
        moved_s: float = 2.0,
        confirm_frames: int = 2,
        ignore_classes: Optional[Set[str]] = None,
    ):
        self.freshness_window_s = freshness_window_s
        self.duplicate_cooldown_s = duplicate_cooldown_s
        self.immediate_reminder_s = immediate_reminder_s
        self.moved_s = moved_s
        self.confirm_frames = confirm_frames
        self.ignore_classes = ignore_classes if ignore_classes is not None else {"streetlight", "two_wheeler", "animal"}

        self._lock = threading.Lock()
        self._frames: deque[Tuple[float, List[ProcessedObject]]] = deque(maxlen=60)
        self._tracks: Dict[str, TrackState] = {}
        self.last_input_time: float = 0.0
        self.last_source: str = "none"

    def _track_key(self, obj: ProcessedObject) -> str:
        if obj.track_id is not None:
            return f"{obj.class_name}#{obj.track_id}"
        return f"{obj.class_name}@{obj.position_zone}"

    def update(
        self,
        objects: List[ProcessedObject],
        now: Optional[float] = None,
        source: str = "simulated",
    ) -> List[SceneAlert]:
        """Update scene memory and return filtered alerts that warrant announcements."""
        t = now if now is not None else time.time()
        alerts: List[SceneAlert] = []

        with self._lock:
            self.last_input_time = t
            self.last_source = source
            self._frames.append((t, list(objects)))

            # Prune old tracks
            expired_keys = [
                k for k, tr in self._tracks.items() if (t - tr.last_seen) > (self.freshness_window_s * 2.0)
            ]
            for k in expired_keys:
                del self._tracks[k]

            tier_rank = {"far": 0, "medium": 1, "near": 2, "immediate": 3}

            for obj in objects:
                # Check confidence against per-class threshold
                if obj.confidence < obj.class_info.min_confidence:
                    continue

                # Auto-alerts respect ignore_classes (e.g. streetlight, two_wheeler, animal)
                if obj.class_name in self.ignore_classes and not obj.is_danger:
                    continue

                key = self._track_key(obj)
                tr = self._tracks.get(key)

                if tr is None:
                    tr = TrackState(
                        key=key,
                        class_name=obj.class_name,
                        first_seen=t,
                        last_seen=t,
                    )
                    self._tracks[key] = tr
                else:
                    tr.frames_seen += 1
                    tr.last_seen = t

                # Must reach confirm_frames to be announced
                if tr.frames_seen < self.confirm_frames:
                    continue

                reason = None
                since_spoken = t - tr.last_spoken_t

                if not tr.is_spoken:
                    reason = "new"
                elif tier_rank.get(obj.proximity_tier, 0) > tier_rank.get(tr.spoken_tier, 0) and since_spoken >= 1.5:
                    reason = "closer"
                elif abs(obj.position_zone - tr.spoken_zone) >= 2 and since_spoken >= self.moved_s:
                    reason = "moved"
                elif obj.is_immediate and since_spoken >= self.immediate_reminder_s:
                    reason = "reminder"

                if reason:
                    tr.is_spoken = True
                    tr.last_spoken_t = t
                    tr.spoken_zone = obj.position_zone
                    tr.spoken_tier = obj.proximity_tier

                    prio = 0 if (obj.is_danger or obj.is_immediate) else 1
                    alerts.append(SceneAlert(obj=obj, reason=reason, priority=prio))

        # Sort alerts: P0 first, then by proximity
        alerts.sort(key=lambda a: (a.priority, -tier_rank.get(a.obj.proximity_tier, 0)))
        return alerts

    def is_fresh(self, now: Optional[float] = None) -> bool:
        t = now if now is not None else time.time()
        with self._lock:
            if not self._frames:
                return False
            return (t - self.last_input_time) <= self.freshness_window_s

    def get_current_objects(self, now: Optional[float] = None) -> List[ProcessedObject]:
        t = now if now is not None else time.time()
        with self._lock:
            if not self._frames or (t - self.last_input_time) > self.freshness_window_s:
                return []
            return list(self._frames[-1][1])

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._tracks.clear()
            self.last_input_time = 0.0

