"""'Speak only what changed' filter (the Delta Filter in SmarSight_V2.pdf).

Per frame it receives analysed objects and returns the few Alerts worth saying:
  new       - first time a confirmed object shows up
  closer    - it moved to a closer proximity tier
  moved     - it crossed to the other side of the user
  reminder  - an obstacle is still IMMEDIATE (repeat every reminder_s)
Static, already-announced objects stay silent. It also reports "path clear" and "crowd".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .models import Alert, Prox, SceneObject

_PROX_NAMES = {"immediate": Prox.IMMEDIATE, "near": Prox.NEAR, "medium": Prox.MEDIUM, "far": Prox.FAR}


@dataclass
class _Track:
    cls: str
    frames: int = 0
    last_seen: float = 0.0
    spoken: bool = False
    spoken_prox: Prox = Prox.FAR
    spoken_dir: int = 0
    last_spoken_t: float = -1e9


@dataclass
class FilterResult:
    alerts: List[Alert] = field(default_factory=list)
    path_clear: bool = False
    crowd: Optional[int] = None


class DeltaFilter:
    def __init__(self, cfg: Dict[str, Any]):
        a = cfg["alerts"]
        self.min_conf = a["min_conf"]
        self.class_min_conf = dict(a.get("class_min_conf") or {})
        self.confirm = max(1, int(a["confirm_frames"]))
        self.max_prox = _PROX_NAMES[a["speak_max_proximity"]]
        self.cooldown = a["cooldown_s"]
        self.reminder = a["reminder_s"]
        self.moved_s = a["moved_s"]
        self.forget = a["forget_s"]
        self.memory = a["memory_s"]
        self.want_clear = a["path_clear_message"]
        self.clear_after = a["clear_after_s"]
        self.crowd_n = a["crowd_threshold"]
        self._tracks: Dict[str, _Track] = {}
        self._hazard_pending_clear = False
        self._last_hazard_seen = -1e9
        self._crowd_active = False
        self._crowd_low_since: Optional[float] = None

    # ------------------------------------------------------------------
    def _conf_ok(self, o: SceneObject) -> bool:
        thr = self.class_min_conf.get(o.cls, o.info.min_conf if o.info.min_conf is not None else self.min_conf)
        return o.conf >= thr

    @staticmethod
    def _key(o: SceneObject) -> str:
        if o.track_id is not None:
            return "%s#%d" % (o.cls, o.track_id)
        return "%s@%d" % (o.cls, o.direction)       # no tracker: class + side bucket

    def update(self, objs: List[SceneObject], now: float) -> FilterResult:
        res = FilterResult()
        seen: Dict[str, List[SceneObject]] = {}
        for o in objs:
            if self._conf_ok(o):
                seen.setdefault(self._key(o), []).append(o)

        close_hazard_now = False
        persons = 0
        for key, group in seen.items():
            o = min(group, key=lambda x: x.prox)         # closest member represents the key
            if o.cls == "person":
                persons += len(group)
            st = self._tracks.get(key)
            if st is None:
                st = self._tracks[key] = _Track(cls=o.cls)
            if now - st.last_seen > self.forget:
                st.frames = 0                            # was gone: must be re-confirmed
            st.frames += 1
            st.last_seen = now

            if o.info.severity <= 1 and o.prox <= Prox.NEAR:
                close_hazard_now = True
            if st.frames < self.confirm:
                continue

            max_prox = Prox.FAR if o.info.severity == 0 else self.max_prox
            if o.prox > max_prox:
                continue

            reason = self._reason(st, o, now)
            if reason:
                st.spoken, st.spoken_prox, st.spoken_dir, st.last_spoken_t = True, o.prox, o.direction, now
                res.alerts.append(Alert(o, reason, count=len(group) if o.track_id is None else 1))
                if o.info.severity <= 1 and o.prox <= Prox.NEAR:
                    self._hazard_pending_clear = True
            elif st.spoken and o.prox - st.spoken_prox >= 2:
                st.spoken_prox = o.prox                  # it went away; allow a later "closer"

        # ---- path clear ----
        if close_hazard_now:
            self._last_hazard_seen = now
        elif self.want_clear and self._hazard_pending_clear and now - self._last_hazard_seen >= self.clear_after:
            res.path_clear = True
            self._hazard_pending_clear = False

        # ---- crowd ----
        if persons >= self.crowd_n:
            self._crowd_low_since = None
            if not self._crowd_active:
                self._crowd_active = True
                res.crowd = persons
        elif self._crowd_active:
            if self._crowd_low_since is None:
                self._crowd_low_since = now
            elif now - self._crowd_low_since > 3.0:
                self._crowd_active = False

        # ---- forget old tracks ----
        for k in [k for k, t in self._tracks.items() if now - t.last_seen > self.memory]:
            del self._tracks[k]
        return res

    def _reason(self, st: _Track, o: SceneObject, now: float) -> Optional[str]:
        if not st.spoken:
            return "new"
        since = now - st.last_spoken_t
        if o.prox < st.spoken_prox and since >= self.cooldown:
            return "closer"
        if abs(o.direction - st.spoken_dir) >= 2 and since >= self.moved_s and o.info.moving:
            return "moved"
        if o.prox == Prox.IMMEDIATE and o.info.severity <= 1 and since >= self.reminder:
            return "reminder"
        return None
