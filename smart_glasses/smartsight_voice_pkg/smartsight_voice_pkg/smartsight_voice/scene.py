"""Scene memory: what the assistant 'records' from the ML model.

* keeps the last few seconds of analysed detections (for 'what did you see?')
* builds the compact JSON scene graph that is injected into the small LLM prompt (PDF 'Live Scene Graph')
* writes spoken alerts to a size-capped JSONL event log (default in RAM: /dev/shm, safe for the SD card)
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from .models import Prox, SceneObject
from .spatial import CLOCK

PROX_WORD = {Prox.IMMEDIATE: "very close", Prox.NEAR: "close", Prox.MEDIUM: "a few steps away", Prox.FAR: "far"}
DIR_WORD = {-2: "on your left", -1: "slightly to your left", 0: "in front of you", 1: "slightly to your right", 2: "on your right"}


class SceneMemory:
    def __init__(self, history_s: float = 10.0):
        self.history_s = history_s
        self._frames: Deque[Tuple[float, List[SceneObject]]] = deque()
        self._lock = threading.Lock()

    def update(self, objs: List[SceneObject], now: float) -> None:
        with self._lock:
            self._frames.append((now, list(objs)))
            while self._frames and now - self._frames[0][0] > self.history_s:
                self._frames.popleft()

    def current(self, now: Optional[float] = None, max_age: float = 1.0) -> List[SceneObject]:
        with self._lock:
            if not self._frames:
                return []
            t, objs = self._frames[-1]
            if now is not None and now - t > max_age:
                return []
            return list(objs)

    def recent_classes(self, now: float, seconds: float = 5.0) -> Dict[str, SceneObject]:
        """Closest sighting of each class during the last `seconds`."""
        out: Dict[str, SceneObject] = {}
        with self._lock:
            for t, objs in self._frames:
                if now - t <= seconds:
                    for o in objs:
                        if o.cls not in out or o.prox < out[o.cls].prox:
                            out[o.cls] = o
        return out

    # ---------------------------------------------------------------- views
    def graph(self, now: Optional[float] = None, limit: int = 8) -> Dict[str, Any]:
        objs = sorted(self.current(now), key=lambda o: (o.info.severity, int(o.prox)))[:limit]
        return {"visible_objects": [
            {"class": o.info.name, "position": DIR_WORD[o.direction], "clock": "%d o'clock" % CLOCK[o.direction],
             "proximity": PROX_WORD[o.prox], "approaching": o.approaching}
            for o in objs]}

    def graph_json(self, now: Optional[float] = None) -> str:
        return json.dumps(self.graph(now), separators=(",", ":"))

    def describe(self, now: Optional[float] = None, limit: int = 4) -> Tuple[str, List[str]]:
        """Template description + keyword list the LLM rewrite must preserve."""
        objs = sorted(self.current(now), key=lambda o: (o.info.severity, int(o.prox)))
        if not objs:
            return "I don't see anything notable in front of you right now.", []
        merged: Dict[Tuple[str, int], List[SceneObject]] = {}
        for o in objs:
            merged.setdefault((o.cls, o.direction), []).append(o)
        bits, keys = [], []
        for (cls, d), group in list(merged.items())[:limit]:
            o = min(group, key=lambda x: x.prox)
            name = o.info.name if len(group) == 1 else "%d %s" % (len(group), o.info.plural or o.info.name + "s")
            bits.append("%s %s, %s" % (name, DIR_WORD[d], PROX_WORD[o.prox]))
            keys += [o.info.name.split()[0], DIR_WORD[d].split()[-1]]
        more = len(merged) - limit
        text = "I can see " + "; ".join(bits) + ("; and %d more" % more if more > 0 else "") + "."
        return text, keys

    def path_status(self, now: Optional[float] = None) -> Tuple[bool, Optional[SceneObject]]:
        """(clear, blocking_object). Blocking = obstacle/hazard in the walking corridor within MEDIUM range."""
        block = [o for o in self.current(now)
                 if o.info.severity <= 1 and abs(o.direction) <= 1 and o.prox <= Prox.MEDIUM]
        if not block:
            return True, None
        return False, min(block, key=lambda o: (o.info.severity, int(o.prox)))


class EventLog:
    """Append-only JSONL with a hard size cap (rotates to .1). Default path is tmpfs."""

    def __init__(self, path: str, max_bytes: int = 2_000_000):
        self.path, self.max_bytes = path, max_bytes
        self._lock = threading.Lock()
        self.enabled = True
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        except OSError:
            self.enabled = False

    def write(self, kind: str, **fields: Any) -> None:
        if not self.enabled:
            return
        rec = {"t": round(time.time(), 3), "kind": kind}
        rec.update(fields)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                if os.path.exists(self.path) and os.path.getsize(self.path) > self.max_bytes:
                    os.replace(self.path, self.path + ".1")
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line)
            except OSError:
                self.enabled = False
