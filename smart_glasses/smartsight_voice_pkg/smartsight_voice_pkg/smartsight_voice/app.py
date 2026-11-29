"""VoiceAssistant - the one object you wire into the SmartSight daemon.

    from smartsight_voice import VoiceAssistant
    va = VoiceAssistant.from_config("config.yaml"); va.start()
    ...
    va.update(detections)        # call from the YOLO loop each frame (cheap, non-blocking)
    va.ask("is the path clear")  # call with STT text
    va.interrupt()               # PTT pressed: stop assistant speech (safety warnings keep playing)
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from .arbiter import AudioArbiter
from .assistant import Assistant
from .config import load_config, resolve_path
from .delta_filter import DeltaFilter
from .llm import LLM
from .models import Detection, P1, P2, Utterance
from .phrasebook import PhraseBook
from .scene import EventLog, SceneMemory
from .spatial import analyze
from .tts import TTSEngine, make_tts

DetLike = Union[Detection, Dict[str, Any]]


class VoiceAssistant:
    def __init__(self, cfg: Dict[str, Any], tts: Optional[TTSEngine] = None, llm: Optional[LLM] = None):
        self.cfg = cfg
        self.log = EventLog(cfg["log"]["path"], cfg["log"]["max_bytes"])
        self.tts = tts if tts is not None else make_tts(cfg)
        self.arbiter = AudioArbiter(self.tts, log=lambda kind, **kw: self.log.write(kind, **kw))
        self.phrases = PhraseBook(cfg)
        self.filter = DeltaFilter(cfg)
        self.scene = SceneMemory()
        self.llm = llm if llm is not None else LLM(cfg)
        self.state: Dict[str, Any] = {"battery_pct": None, "cpu_temp_c": None}
        self._batt_said = set()
        self._temp_said = -1e9
        self._lock = threading.Lock()
        self.assistant = Assistant(self.scene, self.llm,
                                   last_spoken=lambda: self.arbiter.last_spoken.text if self.arbiter.last_spoken else None,
                                   system_state=lambda: dict(self.state), controls=self._control)

    @classmethod
    def from_config(cls, path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None, **kw) -> "VoiceAssistant":
        return cls(load_config(path, overrides), **kw)

    # ------------------------------------------------------------ lifecycle
    def start(self, greet: bool = True) -> None:
        self.arbiter.start()
        msg = self.cfg["system"].get("startup_message")
        if greet and msg:
            self.say(msg, priority=P1, tag="startup")

    def stop(self) -> None:
        self.arbiter.stop()
        self.llm.backend.close()

    # ------------------------------------------------------------ vision input  (call every frame)
    def update(self, detections: Sequence[DetLike], now: Optional[float] = None,
               frame_size: Optional[Sequence[float]] = None) -> List[Utterance]:
        """Feed the ML model's detections. Returns the utterances that were queued (usually empty)."""
        now = time.monotonic() if now is None else now
        dets = [d if isinstance(d, Detection) else Detection.from_dict(d, frame_size) for d in detections]
        objs = [analyze(d, self.cfg) for d in dets]
        out: List[Utterance] = []
        with self._lock:
            self.scene.update(objs, now)
            res = self.filter.update(objs, now)
        if res.alerts:
            u = self.phrases.compose(res.alerts)
            if u:
                self.arbiter.say(u)
                out.append(u)
        if res.crowd:
            u = self.phrases.crowd(res.crowd)
            self.arbiter.say(u)
            out.append(u)
        if res.path_clear:
            u = self.phrases.path_clear()
            self.arbiter.say(u)
            out.append(u)
        return out

    # ------------------------------------------------------------ voice input / output
    def ask(self, text: str, now: Optional[float] = None) -> str:
        u = self.assistant.handle(text, now)
        self.log.write("ask", question=text, answer=u.text, source=u.meta.get("source"))
        self.arbiter.say(Utterance(u.text, P2, tag="assistant", ttl=u.ttl, meta=u.meta))
        return u.text

    def say(self, text: str, priority: int = P2, tag: str = "", ttl: float = 10.0, chatty: bool = False) -> None:
        self.arbiter.say(Utterance(text, priority, tag=tag, ttl=ttl, chatty=chatty))

    def interrupt(self) -> None:
        self.arbiter.interrupt()

    # ------------------------------------------------------------ system hooks (MAX17048, thermal...)
    def notify_battery(self, pct: int, charging: bool = False) -> None:
        self.state["battery_pct"] = int(pct)
        if charging:
            self._batt_said.clear()
            return
        for th in sorted(self.cfg["system"]["battery_thresholds"]):
            if pct <= th and th not in self._batt_said:
                self._batt_said.add(th)
                self.say("Battery low, %d percent." % pct if th > 5 else "Battery critical, %d percent. Please charge soon." % pct,
                         priority=P1, tag="battery", ttl=8.0)
                break

    def notify_temperature(self, cpu_c: float) -> None:
        self.state["cpu_temp_c"] = cpu_c
        now = time.monotonic()
        if cpu_c >= self.cfg["system"]["thermal_warn_c"] and now - self._temp_said > 120:
            self._temp_said = now
            self.say("The glasses are getting warm.", priority=P1, tag="thermal", ttl=8.0)

    # ------------------------------------------------------------ voice controls
    def _control(self, what: str) -> Optional[str]:
        if what == "quiet":
            self.arbiter.set_quiet(True)
            return "Okay, I'll stay quiet except for safety warnings."
        if what == "resume":
            self.arbiter.set_quiet(False)
            return "I'm back."
        t = self.cfg["tts"]
        if what in ("faster", "slower"):
            t["speed"] = round(min(1.6, max(0.7, t["speed"] + (0.1 if what == "faster" else -0.1))), 2)
            return self._retune("Speaking %s." % what)
        if what in ("louder", "softer"):
            t["volume"] = round(min(2.0, max(0.3, t["volume"] + (0.2 if what == "louder" else -0.2))), 2)
            return self._retune("Okay, %s." % what)
        return None

    def _retune(self, msg: str) -> str:
        """Re-create the TTS engine with the new speed/volume (cache keys change, so old audio is not reused)."""
        try:
            new = make_tts(self.cfg, engine=self.tts.name, fallback=False)
            self.tts = new
            self.arbiter.tts = new
        except Exception:
            pass
        return msg
