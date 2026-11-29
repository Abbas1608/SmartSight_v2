"""NLP layer #1 - deterministic phrase engine (the 'reflex' tier, < 1 ms, 0 MB RAM).

Detections become natural English: urgency opener + object + where + how close.
  table, ahead, immediate   -> "Stop, table in front."
  stairs_down, ahead, near  -> "Careful, stairs going down in front."
  car approaching from right-> "Careful, car approaching from your right."
This path never touches the LLM, so a warning is spoken in milliseconds.

Hindi/Marathi: add another entry to STRINGS (same keys) and pass lang="hi" - see docs/FEATURES.md.
"""
from __future__ import annotations

import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .models import Alert, P0, P1, Prox, SceneObject, Utterance
from .spatial import CLOCK
from .vocab import CLASS_INFO

NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}

STRINGS: Dict[str, Dict[str, Any]] = {
    "en": {
        "where": {0: ["in front"], -1: ["slightly to your left"], 1: ["slightly to your right"],
                  -2: ["on your left"], 2: ["on your right"]},
        "where_variety": {0: ["in front", "straight ahead", "directly ahead"]},
        "where_clock": "at {n} o'clock",
        "approach": {0: "approaching ahead", -1: "approaching from slightly left", 1: "approaching from slightly right",
                     -2: "approaching from your left", 2: "approaching from your right"},
        "far_tail": "some distance away",
        "stop": ["Stop"], "careful": ["Careful"], "heads_up": ["Heads up"],
        "closer_tail": "getting closer",
        "moved_now": "now {where}",
        "also": "Also, ", "more": "Plus {n} more nearby.",
        "several": "several",
        "clear": "Path clear.",
        "crowd": "Crowded area, {n} people around you.",
    }
}


class PhraseBook:
    def __init__(self, cfg: Dict[str, Any], lang: str = "en", rng: Optional[random.Random] = None):
        a = cfg["alerts"]
        self.S = STRINGS[lang]
        self.max_items = int(a["max_items"])
        self.clock = bool(a["use_clock_face"])
        self.variety = bool(a["variety"])
        self.rng = rng or random.Random()

    # ---------------------------------------------------------------- pieces
    def _pick(self, options: List[str]) -> str:
        return self.rng.choice(options) if (self.variety and len(options) > 1) else options[0]

    def where(self, direction: int) -> str:
        if self.clock:
            return self.S["where_clock"].format(n=CLOCK[direction]) if direction != 0 else self._pick(self.S["where"][0])
        table = self.S["where_variety"] if (self.variety and direction in self.S["where_variety"]) else self.S["where"]
        return self._pick(table[direction])

    def _label(self, o: SceneObject, count: int) -> str:
        if count <= 1:
            return o.info.name
        plural = o.info.plural or (o.info.name + "s")
        return "%s %s" % (NUMBER_WORDS.get(count, self.S["several"]), plural)

    # ---------------------------------------------------------------- sentence
    def _sentence(self, a: Alert) -> str:
        o = a.obj
        label = self._label(o, a.count)
        if o.approaching and o.info.moving:
            body = "%s %s" % (label, self.S["approach"][o.direction])
        else:
            body = "%s %s" % (label, self.where(o.direction))
        sev, prox = o.info.severity, o.prox

        if a.reason == "moved":
            return _cap("%s %s." % (label, self.S["moved_now"].format(where=self.where(o.direction))))
        if prox == Prox.IMMEDIATE:
            opener = self._pick(self.S["stop"]) + ("!" if sev == 0 else ",")
            return "%s %s." % (opener, _cap_after(body, opener))
        if a.reason == "closer":
            if prox == Prox.NEAR:                    # already warned earlier: short and urgent now
                return "%s %s." % (self._pick(self.S["careful"]) + ",", body)
            return _cap("%s, %s." % (body, self.S["closer_tail"]))
        if sev == 0:
            opener = self._pick(self.S["careful"] if prox == Prox.NEAR else self.S["heads_up"]) + ","
            if prox == Prox.FAR:
                return _cap("%s, %s." % (body, self.S["far_tail"]))
            return "%s %s." % (opener, body)
        if prox == Prox.NEAR:
            return "%s %s." % (self._pick(self.S["careful"]) + ",", body)
        if prox == Prox.FAR:
            return _cap("%s, %s." % (body, self.S["far_tail"]))
        return _cap(body + ".")

    # ---------------------------------------------------------------- compose
    def compose(self, alerts: List[Alert]) -> Optional[Utterance]:
        if not alerts:
            return None
        groups = self._merge(alerts)
        groups.sort(key=lambda a: (a.obj.info.severity, int(a.obj.prox), abs(a.obj.direction)))
        chosen, rest = groups[: self.max_items], groups[self.max_items:]
        parts = []
        for i, g in enumerate(chosen):
            s = self._sentence(g)
            if i > 0:
                s = self.S["also"] + s[0].lower() + s[1:]
            parts.append(s)
        if rest:
            parts.append(self.S["more"].format(n=len(rest)))
        top = chosen[0].obj
        critical = top.info.severity == 0 and top.prox <= Prox.MEDIUM
        critical = critical or any(g.obj.info.severity == 0 and g.obj.prox <= Prox.NEAR for g in chosen)
        prio = P0 if critical else P1
        return Utterance(
            text=" ".join(parts),
            priority=prio,
            tag="nav:%s:%d" % (top.cls, top.direction),
            ttl=1.5 if prio == P0 else 2.5,
            meta={"facts": self.facts(chosen), "classes": [g.obj.cls for g in chosen]},
        )

    @staticmethod
    def _merge(alerts: List[Alert]) -> List[Alert]:
        """Same class + same direction in one frame -> 'two chairs on your left'."""
        merged: Dict[Tuple[str, int], Alert] = {}
        for a in alerts:
            k = (a.obj.cls, a.obj.direction)
            if k in merged:
                m = merged[k]
                m.count += a.count
                if a.obj.prox < m.obj.prox:
                    m.obj = a.obj
            else:
                merged[k] = Alert(a.obj, a.reason, a.count)
        return list(merged.values())

    def facts(self, alerts: Iterable[Alert]) -> List[str]:
        out = []
        for a in alerts:
            out.append("%s %s %s" % (a.obj.info.name, self.where(a.obj.direction), a.obj.prox.name.lower()))
        return out

    # ---------------------------------------------------------------- misc messages
    def path_clear(self) -> Utterance:
        return Utterance(self.S["clear"], P1, tag="clear", ttl=2.0, chatty=True)

    def crowd(self, n: int) -> Utterance:
        return Utterance(self.S["crowd"].format(n=n), P1, tag="crowd", ttl=3.0)

    # ---------------------------------------------------------------- pre-render list
    CORE = ("person", "table", "chair", "pole", "wall", "curb", "stairs_up", "dog", "cow", "bicycle",
            "bench", "trash_can", "glass_door", "speed_breaker", "puddle", "tree", "barrier", "bollard")

    def enumerate_phrases(self, scope: str = "core") -> List[str]:
        """Sentences the engine can say for ONE object, used to pre-render the audio cache.
        scope='core': all critical hazards + the common obstacles (fast to build);  'all': every known class."""
        saved = (self.variety, self.clock)
        self.variety = False
        out = set()
        for key, info in CLASS_INFO.items():
            if scope == "core" and info.severity > 0 and key not in self.CORE:
                continue
            for d in (-2, -1, 0, 1, 2):
                for prox in Prox:
                    if info.severity > 0 and prox == Prox.FAR:
                        continue                        # far obstacles are not announced by default
                    for reason in ("new", "closer", "moved"):
                        if reason == "moved" and not info.moving:
                            continue
                        for appr in ((False, True) if info.moving else (False,)):
                            obj = SceneObject(key, info, 1.0, d, prox, appr)
                            out.add(self._sentence(Alert(obj, reason)))
        out.update([self.S["clear"]])
        self.variety, self.clock = saved
        return sorted(out)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _cap_after(body: str, opener: str) -> str:
    """After 'Stop!' a new sentence starts (capital); after 'Stop,' it continues (lower-case)."""
    return _cap(body) if opener.endswith("!") else body
