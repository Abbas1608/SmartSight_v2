"""Smart Sight - Complete Multilingual AI Voice Assistant.

Coordinates detection ingestion, scene memory, multilingual response generation,
and low-latency audio arbitration.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import yaml

_PACKAGE_DIR = Path(__file__).resolve().parent

from detection.schema import DetectionEvent, RawDetection
from detection.adapter import DetectionAdapter, ProcessedObject
from detection.scene_memory import SceneMemory, SceneAlert
from multilingual.vocab import get_class_info
from multilingual.phrasebook import PhraseBook
from multilingual.response_generator import ResponseGenerator
from assistant.language_manager import LanguageManager
from assistant.intent_router import IntentRouter
from assistant.query_processor import QueryProcessor
from assistant.assistant_core import AssistantCore, ConversationTurn
from speech.audio_cache import AudioCache
from speech.audio_manager import (
    AudioManager,
    P0_HAZARD,
    P1_OBSTACLE,
    P2_ASSISTANT,
    P3_INFO,
)
from speech.tts import TTSEngine, make_tts_engine
from speech.asr import ASREngine, make_asr_engine
from speech.wake_word import WakeWordDetector


class SmartSightVoiceAssistant:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        tts: Optional[TTSEngine] = None,
        asr: Optional[ASREngine] = None,
        cache: Optional[AudioCache] = None,
    ):
        self.config = config or self._load_default_config()

        # 1. Audio Cache & Hardware Drivers
        cache_dir = self.config.get("audio", {}).get("cache_dir", "assets/audio_cache")
        cp = Path(cache_dir)
        if not cp.is_absolute() and not cp.exists() and (_PACKAGE_DIR / cp).exists():
            cache_dir = str(_PACKAGE_DIR / cp)
        self.cache = cache or AudioCache(cache_dir=cache_dir)
        self.tts = tts or make_tts_engine(self.config, self.cache)
        self.asr = asr or make_asr_engine(self.config)

        # 2. Priority Audio Arbiter
        max_q = self.config.get("audio", {}).get("max_queue_size", 8)
        self.audio_manager = AudioManager(self.tts, max_queue_size=max_q)

        # 3. Detection Ingestion & Spatial Tracking
        sp_cfg = self.config.get("spatial", {})
        self.adapter = DetectionAdapter(
            left_boundary=sp_cfg.get("zones", {}).get("left_boundary", 0.38),
            right_boundary=sp_cfg.get("zones", {}).get("right_boundary", 0.62),
            immediate_area=sp_cfg.get("closeness", {}).get("immediate_area", 0.35),
            near_area=sp_cfg.get("closeness", {}).get("near_area", 0.18),
            medium_area=sp_cfg.get("closeness", {}).get("medium_area", 0.08),
        )

        det_cfg = self.config.get("detection", {})
        self.scene_memory = SceneMemory(
            freshness_window_s=det_cfg.get("freshness_window_s", 60.0),   # 60s so REPL inject stays alive
            duplicate_cooldown_s=det_cfg.get("duplicate_cooldown_s", 5.0),
            immediate_reminder_s=det_cfg.get("immediate_reminder_s", 3.0),
            moved_s=det_cfg.get("moved_s", 2.0),
            confirm_frames=det_cfg.get("confirm_frames", 1),   # 1 = instant confirmation in REPL
        )

        # 4. Multilingual & Language Processing Layer
        lang_cfg = self.config.get("language", {})
        self.language_manager = LanguageManager(
            config_path=lang_cfg.get("persistent_file", "config/language_config.json"),
            default_lang=lang_cfg.get("default", "en"),
            default_mode=lang_cfg.get("mode", "auto"),
        )
        self.phrasebook = PhraseBook(default_lang=self.language_manager.active_language)
        self.response_generator = ResponseGenerator(self.phrasebook)

        # 5. Intent Router & Conversational Core
        self.intent_router = IntentRouter()
        self.query_processor = QueryProcessor(
            scene_memory=self.scene_memory,
            response_generator=self.response_generator,
            language_manager=self.language_manager,
        )
        self.assistant_core = AssistantCore(
            intent_router=self.intent_router,
            query_processor=self.query_processor,
        )

        # 6. Wake Word Detector
        ww_phrase = self.config.get("speech", {}).get("wake_word", "hey smart sight")
        self.wake_word = WakeWordDetector(
            wake_phrase=ww_phrase,
            on_detected=self.interrupt,
        )

        # Metrics & Telemetry
        self.latency_metrics: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    @classmethod
    def from_config_file(cls, path: str = "config/settings.yaml") -> "SmartSightVoiceAssistant":
        p = Path(path)
        if not p.is_absolute() and not p.exists() and (_PACKAGE_DIR / p).exists():
            path = str(_PACKAGE_DIR / p)
        cfg = cls._load_config(path)
        return cls(cfg)

    @staticmethod
    def _load_config(path: str) -> Dict[str, Any]:
        p = Path(path)
        if not p.is_absolute() and not p.exists() and (_PACKAGE_DIR / p).exists():
            p = _PACKAGE_DIR / p
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    @classmethod
    def _load_default_config(cls) -> Dict[str, Any]:
        path = "config/settings.yaml"
        p = Path(path)
        if not p.is_absolute() and not p.exists() and (_PACKAGE_DIR / p).exists():
            path = str(_PACKAGE_DIR / p)
        if os.path.exists(path):
            return cls._load_config(path)
        return {
            "language": {"default": "en", "mode": "auto", "persistent_file": "config/language_config.json"},
            "detection": {"freshness_window_s": 4.0, "duplicate_cooldown_s": 5.0, "immediate_reminder_s": 3.0, "confirm_frames": 2},
            "spatial": {"zones": {"left_boundary": 0.38, "right_boundary": 0.62}},
            "audio": {"cache_dir": "assets/audio_cache", "max_queue_size": 8},
            "speech": {"tts_engine": "auto", "asr_engine": "auto", "wake_word": "hey smart sight"},
        }

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------
    def start(self, greet: bool = True) -> None:
        self.audio_manager.start()
        if greet:
            lang = self.language_manager.active_language
            msg = self.phrasebook.format_startup(lang)
            self.audio_manager.speak(msg, priority=P1_OBSTACLE, language=lang, tag="startup")

    def stop(self) -> None:
        self.audio_manager.stop()

    # -------------------------------------------------------------------------
    # Vision Detection Pipeline (Call per frame or batch)
    # -------------------------------------------------------------------------
    def update(
        self,
        event_or_detections: Union[DetectionEvent, List[Dict[str, Any]], Dict[str, Any]],
        now: Optional[float] = None,
        source: str = "simulated",
        speak_alerts: bool = True,
    ) -> List[SceneAlert]:
        """Ingest detection results and queue spoken obstacle announcements."""
        t0 = time.perf_counter()
        t = now if now is not None else time.time()

        # Normalize incoming format to DetectionEvent
        if isinstance(event_or_detections, DetectionEvent):
            event = event_or_detections
        elif isinstance(event_or_detections, dict):
            event = DetectionEvent.from_dict(event_or_detections)
        else:
            event = DetectionEvent(source=source, timestamp=t, detections=[
                RawDetection.from_dict(d) for d in event_or_detections
            ])

        # 1. Process spatial positions & closeness tiers
        processed_objects = self.adapter.process_event(event)

        # 2. Update scene memory and run delta filter
        alerts = self.scene_memory.update(processed_objects, now=t, source=event.source)

        # 3. Format and dispatch audio announcements only if speak_alerts is True
        if speak_alerts:
            active_lang = self.language_manager.active_language
            for alert in alerts:
                obj = alert.obj
                spoken_text = self.phrasebook.format_alert(
                    cls_info=obj.class_info,
                    position=obj.position_zone,
                    is_immediate=obj.is_immediate,
                    lang=active_lang,
                )
                tag = f"alert:{obj.class_name}:{obj.position_zone}"
                ttl = 1.5 if alert.priority == P0_HAZARD else 3.0
                self.audio_manager.speak(
                    text=spoken_text,
                    priority=alert.priority,
                    language=active_lang,
                    tag=tag,
                    ttl_s=ttl,
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.latency_metrics.append({
                "type": "detection_update",
                "objects_count": len(processed_objects),
                "alerts_count": len(alerts),
                "latency_ms": elapsed_ms,
                "timestamp": t,
            })
            if len(self.latency_metrics) > 1000:
                self.latency_metrics.pop(0)

        return alerts

    # -------------------------------------------------------------------------
    # Conversational Speech & Voice Query Pipeline
    # -------------------------------------------------------------------------
    def ask(self, user_query: str, now: Optional[float] = None) -> ConversationTurn:
        """Handle a spoken or typed question from the user."""
        t0 = time.perf_counter()
        t = now if now is not None else time.time()

        # Check wake word
        cleaned_query = self.wake_word.strip_wake_word(user_query)
        if not cleaned_query:
            cleaned_query = user_query

        # Execute conversation turn
        turn = self.assistant_core.handle_query(cleaned_query, now=t)

        # Queue assistant response with P2 priority (interruptible by P0 hazards)
        self.audio_manager.speak(
            text=turn.response_text,
            priority=P2_ASSISTANT,
            language=turn.response_language,
            tag="assistant_response",
            ttl_s=10.0,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.latency_metrics.append({
                "type": "voice_query",
                "intent": turn.matched_intent,
                "latency_ms": elapsed_ms,
                "timestamp": t,
            })

        return turn

    def interrupt(self) -> None:
        """Push-to-Talk (PTT) barge-in button: silence assistant/informational speech."""
        self.audio_manager.interrupt(min_priority=P2_ASSISTANT)

    # -------------------------------------------------------------------------
    # Language Management
    # -------------------------------------------------------------------------
    def switch_language(self, target_lang: str) -> str:
        """Explicitly switch persistent language."""
        ok = self.language_manager.set_locked_language(target_lang)
        if ok:
            confirmation = self.phrasebook.format_language_switched(target_lang)
            self.audio_manager.speak(confirmation, priority=P1_OBSTACLE, language=target_lang, tag="lang_switch")
            return confirmation
        return "Invalid language."

    def set_auto_language_mode(self) -> str:
        """Switch to AUTO language detection mode."""
        self.language_manager.set_auto_mode()
        lang = self.language_manager.active_language
        confirmation = self.phrasebook.format_auto_language_set(lang)
        self.audio_manager.speak(confirmation, priority=P1_OBSTACLE, language=lang, tag="auto_mode")
        return confirmation

    # -------------------------------------------------------------------------
    # Telemetry & Diagnostics
    # -------------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            latencies = [m["latency_ms"] for m in self.latency_metrics[-50:]] if self.latency_metrics else [0.0]

        return {
            "active_language": self.language_manager.active_language,
            "language_mode": self.language_manager.mode,
            "scene_fresh": self.scene_memory.is_fresh(),
            "visible_objects": [
                {
                    "class": o.class_name,
                    "confidence": o.confidence,
                    "zone": "left" if o.position_zone == -1 else ("right" if o.position_zone == 1 else "center"),
                    "tier": o.proximity_tier,
                    "is_danger": o.is_danger,
                }
                for o in self.scene_memory.get_current_objects()
            ],
            "audio_cache_hits": self.cache.hits,
            "audio_cache_misses": self.cache.misses,
            "audio_cache_hit_rate": f"{self.cache.hit_rate * 100:.1f}%",
            "spoken_count": self.audio_manager.spoken_count,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        }

