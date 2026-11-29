"""Interactive Conversational Assistant Core."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional
from .intent_router import IntentRouter
from .query_processor import QueryProcessor


@dataclass
class ConversationTurn:
    user_query: str
    detected_language: str
    matched_intent: str
    response_text: str
    response_language: str
    latency_ms: float
    timestamp: float


class AssistantCore:
    def __init__(
        self,
        intent_router: IntentRouter,
        query_processor: QueryProcessor,
    ):
        self.intent_router = intent_router
        self.query_processor = query_processor
        self.last_spoken_response: Optional[str] = None
        self.history: list[ConversationTurn] = []

    def handle_query(
        self,
        user_query: str,
        now: Optional[float] = None,
    ) -> ConversationTurn:
        """Handle a typed or transcribed user query."""
        start_t = time.perf_counter()
        t = now if now is not None else time.time()

        # 1. Match intent and identify language
        match = self.intent_router.route(user_query)

        # 2. Process query against scene memory
        resp = self.query_processor.process_query(
            match=match,
            last_spoken=self.last_spoken_response,
            now=t,
        )

        latency = (time.perf_counter() - start_t) * 1000.0
        self.last_spoken_response = resp

        turn = ConversationTurn(
            user_query=user_query,
            detected_language=match.detected_language,
            matched_intent=match.intent,
            response_text=resp,
            response_language=self.query_processor.language_manager.get_effective_language(match.detected_language),
            latency_ms=latency,
            timestamp=t,
        )
        self.history.append(turn)
        return turn

