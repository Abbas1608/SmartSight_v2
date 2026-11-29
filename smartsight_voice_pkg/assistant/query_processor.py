"""Query processor linking intent resolution to SceneMemory retrieval."""
from __future__ import annotations

from typing import Optional
from detection.scene_memory import SceneMemory
from multilingual.response_generator import ResponseGenerator
from .intent_router import IntentMatch
from .language_manager import LanguageManager


class QueryProcessor:
    def __init__(
        self,
        scene_memory: SceneMemory,
        response_generator: ResponseGenerator,
        language_manager: LanguageManager,
    ):
        self.scene_memory = scene_memory
        self.response_generator = response_generator
        self.language_manager = language_manager

    def process_query(
        self,
        match: IntentMatch,
        last_spoken: Optional[str] = None,
        now: Optional[float] = None,
    ) -> str:
        """Process intent and return conversational speech response."""
        # Handle language switching immediately
        if match.intent == "switch_language":
            target = match.params.get("target_language", "en")
            self.language_manager.set_locked_language(target)
            return self.response_generator.generate_response(
                intent="switch_language",
                scene_objects=[],
                is_fresh=True,
                lang=target,
                intent_params=match.params,
            )

        if match.intent == "set_auto_language":
            self.language_manager.set_auto_mode()
            effective_lang = self.language_manager.get_effective_language(match.detected_language)
            return self.response_generator.generate_response(
                intent="set_auto_language",
                scene_objects=[],
                is_fresh=True,
                lang=effective_lang,
            )

        # Determine output language
        effective_lang = self.language_manager.get_effective_language(match.detected_language)

        # Retrieve scene memory state
        is_fresh = self.scene_memory.is_fresh(now)
        objects = self.scene_memory.get_current_objects(now)

        return self.response_generator.generate_response(
            intent=match.intent,
            scene_objects=objects,
            is_fresh=is_fresh,
            last_spoken=last_spoken,
            lang=effective_lang,
            intent_params=match.params,
        )

