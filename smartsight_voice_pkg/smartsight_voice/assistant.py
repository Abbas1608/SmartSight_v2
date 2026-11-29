"""Dexter-lite: answers spoken/typed questions.

Tier 1 (reflex, < 5 ms): regex intents answered from the scene memory - no LLM, no RAM.
Tier 2 (LLM)          : open questions, answered by the small LLM with the live scene graph injected.
Speech-to-text is NOT part of this file: feed it text from your STT (sherpa-onnx Moonshine/SenseVoice,
see SmarSight_V2.pdf stage 2) via VoiceAssistant.ask(text).
"""
from __future__ import annotations

import re
import time
from typing import Callable, Dict, Optional, Tuple

from .llm import LLM
from .models import P2, Prox, Utterance
from .scene import SceneMemory
from .vocab import CLASS_INFO, canonical

R = re.compile
INTENTS = [
    ("quiet",   R(r"\b(quiet|mute|silence|shut up|stop talking|be quiet)\b")),
    ("resume",  R(r"\b(unmute|resume|talk again|speak again|start talking)\b")),
    ("repeat",  R(r"\b(repeat|say (that )?again|what did you (just )?say|come again)\b")),
    ("clear",   R(r"\b(path|way|road|front)\b.*\b(clear|free|blocked|safe)\b|\b(clear|free|blocked)\b.*\b(ahead|front|path)\b|can i (walk|go|move)")),
    ("battery", R(r"\b(battery|charge|power left)\b")),
    ("status",  R(r"\b(status|temperature|how are you doing|system)\b")),
    ("where",   R(r"\bwhere (is|are)\b|\b(is|are) there (a|an|any)\b|\bany (stairs|steps|vehicles?|cars?|people|persons?)\b")),
    ("describe", R(r"\b(what('s| is| do you)?|describe|tell me).*(around|see|front|ahead|surround|there|scene)|\bwhat do you see\b|\bsurroundings\b")),
    ("louder",  R(r"\b(louder|volume up|speak up)\b")),
    ("softer",  R(r"\b(softer|quieter voice|volume down|lower (the )?volume)\b")),
    ("faster",  R(r"\b(faster|speed up|talk faster)\b")),
    ("slower",  R(r"\b(slower|slow down|talk slower)\b")),
]


class Assistant:
    def __init__(self, scene: SceneMemory, llm: LLM, last_spoken: Callable[[], Optional[str]],
                 system_state: Callable[[], Dict], controls: Callable[[str], Optional[str]]):
        self.scene, self.llm = scene, llm
        self._last_spoken, self._state, self._controls = last_spoken, system_state, controls

    # ------------------------------------------------------------------
    def intent(self, text: str) -> Optional[str]:
        t = text.lower().strip()
        for name, rx in INTENTS:
            if rx.search(t):
                return name
        return None

    def handle(self, text: str, now: Optional[float] = None) -> Utterance:
        now = time.monotonic() if now is None else now
        reply, source = self._answer(text, now)
        return Utterance(reply, P2, tag="assistant", ttl=15.0, meta={"source": source, "question": text})

    # ------------------------------------------------------------------
    def _answer(self, text: str, now: float) -> Tuple[str, str]:
        it = self.intent(text)
        if it in ("quiet", "resume", "louder", "softer", "faster", "slower"):
            return (self._controls(it) or "Okay."), "reflex"
        if it == "repeat":
            return (self._last_spoken() or "I haven't said anything yet."), "reflex"
        if it == "clear":
            return self._path(now), "reflex"
        if it == "battery":
            b = self._state().get("battery_pct")
            return ("Battery is at %d percent." % b if b is not None else "I can't read the battery right now."), "reflex"
        if it == "status":
            s = self._state()
            parts = []
            if s.get("battery_pct") is not None:
                parts.append("battery %d percent" % s["battery_pct"])
            if s.get("cpu_temp_c") is not None:
                parts.append("temperature %d degrees" % s["cpu_temp_c"])
            return ("All systems running" + (", " + ", ".join(parts) if parts else "") + "."), "reflex"
        if it == "where":
            r = self._find(text, now)
            if r:
                return r, "reflex"
        if it == "describe":
            return self._describe(now), "reflex+llm"

        # open question -> small LLM with the scene graph, template fallback
        ans = self.llm.answer(text, self.scene.graph_json(now))
        if ans:
            return ans, "llm"
        if self.llm.available:
            return "Sorry, I couldn't work that out. " + self.scene.describe(now)[0], "fallback"
        return "I can help with what is around you, the path ahead, and battery. " + self.scene.describe(now)[0], "fallback"

    # ------------------------------------------------------------------
    def _describe(self, now: float) -> str:
        text, keys = self.scene.describe(now)
        if keys:
            nice = self.llm.rewrite(text, keys)
            if nice:
                return nice
        return text

    def _path(self, now: float) -> str:
        clear, obj = self.scene.path_status(now)
        if clear:
            return "I don't see anything blocking the way right now, but stay alert."
        from .scene import DIR_WORD, PROX_WORD
        return "Not clear. %s %s, %s." % (obj.info.name.capitalize(), DIR_WORD[obj.direction], PROX_WORD[obj.prox])

    def _find(self, text: str, now: float) -> Optional[str]:
        t = text.lower()
        want = None
        recent = self.scene.recent_classes(now, 3)
        if "stair" in t or "step" in t:
            hits = [k for k in ("stairs_down", "stairs_up", "stairs") if k in recent]
            want = hits[0] if hits else "stairs_down"
        else:
            for key, info in CLASS_INFO.items():
                words = {info.name.lower(), key.replace("_", " ")}
                if info.alt:
                    words.add(info.alt)
                if any(w in t for w in words):
                    want = key
                    break
            if want is None:
                if "vehicle" in t:
                    want = "car"
                elif "people" in t:
                    want = "person"
                else:
                    return None
        from .scene import DIR_WORD, PROX_WORD
        o = recent.get(want)
        name = CLASS_INFO[want].name if want in CLASS_INFO else want.replace("_", " ")
        if o is None:
            if want.startswith("stairs"):
                return "I don't see any stairs right now."
            return "I don't see %s right now." % ("any " + name if not name.endswith("s") else name)
        return "Yes, %s %s, %s." % (o.info.name, DIR_WORD[o.direction], PROX_WORD[o.prox])
