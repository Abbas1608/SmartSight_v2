"""Contextual response generator based strictly on latest SceneMemory."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from .vocab import ClassInfo, get_class_info
from .phrasebook import PhraseBook, POS_LEFT, POS_CENTER, POS_RIGHT


class ResponseGenerator:
    def __init__(self, phrasebook: PhraseBook):
        self.phrasebook = phrasebook
        # Persistent last-known cache so the assistant can answer even when
        # the freshness window has expired — gives a "last seen" answer instead
        # of the useless "no info" fallback.
        self._last_known_objects: List[Any] = []

    def generate_response(
        self,
        intent: str,
        scene_objects: List[Any],
        is_fresh: bool,
        last_spoken: Optional[str] = None,
        lang: str = "en",
        intent_params: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Formulate a localised, factual response based on SceneMemory.

        Smart fallback hierarchy:
          1. Language / repeat commands  → always work, no scene needed.
          2. Fresh scene with objects    → answer directly.
          3. Fresh scene but empty       → "nothing detected right now."
          4. Stale scene, last-known data exist → prefix answer with
             "based on last scan …" so the user still gets useful info.
          5. Nothing ever seen           → "no info" (last resort only).
        """
        # ── Commands that never need scene data ─────────────────────────────
        if intent == "switch_language":
            target = (intent_params or {}).get("target_language", "en")
            return self.phrasebook.format_language_switched(target)

        if intent == "set_auto_language":
            return self.phrasebook.format_auto_language_set(lang)

        if intent == "repeat_last_announcement":
            if last_spoken:
                return last_spoken
            if lang == "hi":
                return "मैंने अभी कुछ नहीं कहा है।"
            if lang == "mr":
                return "मी अजून काहीही बोललो नाही."
            return "I haven't said anything yet."

        # ── Update persistent cache whenever we have fresh objects ──────────
        if is_fresh and scene_objects:
            self._last_known_objects = list(scene_objects)

        # ── Decide which data to use ────────────────────────────────────────
        if is_fresh and scene_objects:
            objects_to_use = scene_objects
            stale_prefix = ""
        elif self._last_known_objects:
            # Stale but we have something — tell the user it's from last scan
            objects_to_use = self._last_known_objects
            if lang == "hi":
                stale_prefix = "पिछली जानकारी के अनुसार, "
            elif lang == "mr":
                stale_prefix = "शेवटच्या स्कॅननुसार, "
            else:
                stale_prefix = "Based on last scan, "
        else:
            # Truly nothing ever seen
            return self.phrasebook.format_no_detection_info(lang)

        answer = self._route_intent(intent, objects_to_use, lang, intent_params)
        return stale_prefix + answer if stale_prefix else answer

    # -------------------------------------------------------------------------
    # Intent routing
    # -------------------------------------------------------------------------
    def _route_intent(
        self,
        intent: str,
        objects: List[Any],
        lang: str,
        intent_params: Optional[Dict[str, Any]],
    ) -> str:
        if intent == "describe_ahead":
            return self._describe_zone(objects, POS_CENTER, lang)
        if intent == "check_left":
            return self._describe_zone(objects, POS_LEFT, lang)
        if intent == "check_right":
            return self._describe_zone(objects, POS_RIGHT, lang)
        if intent == "describe_scene":
            return self._describe_entire_scene(objects, lang)
        if intent == "check_obstacles":
            return self._check_category(objects, {"obstacle", "hazard", "vehicle"}, lang)
        if intent == "check_stairs":
            return self._check_classes(objects, {"downstairs", "upstairs"}, lang)
        if intent == "check_vehicles":
            return self._check_classes(objects, {"car", "truck", "bus", "two_wheeler"}, lang)
        if intent == "check_people":
            return self._check_classes(objects, {"person"}, lang)
        if intent == "check_potholes":
            return self._check_classes(objects, {"pothole"}, lang)
        # Unknown intent but we DO have objects — describe the full scene
        return self._describe_entire_scene(objects, lang)

    # -------------------------------------------------------------------------
    # Internal query builders
    # -------------------------------------------------------------------------
    def _describe_zone(self, objects: List[Any], target_pos: int, lang: str) -> str:
        matches = [o for o in objects if o.position_zone == target_pos]
        if not matches:
            # Nothing in that zone — but report everything else as context
            if objects:
                return self._describe_entire_scene(objects, lang)
            if lang == "hi":
                pos_str = "बाईं ओर" if target_pos == POS_LEFT else ("दाईं ओर" if target_pos == POS_RIGHT else "सामने")
                return f"{pos_str} कोई वस्तु नहीं दिख रही है।"
            if lang == "mr":
                pos_str = "डाव्या बाजूला" if target_pos == POS_LEFT else ("उजव्या बाजूला" if target_pos == POS_RIGHT else "समोर")
                return f"{pos_str} कोणतीही वस्तू दिसत नाही."
            loc = "on your left" if target_pos == POS_LEFT else ("on your right" if target_pos == POS_RIGHT else "ahead")
            return f"I don't see anything notable {loc}."

        items = [o.class_info.get_display_name(lang) for o in matches]
        unique_items = list(dict.fromkeys(items))
        joined = ", ".join(unique_items)

        if lang == "hi":
            pos_str = "आपकी बाईं ओर" if target_pos == POS_LEFT else ("आपकी दाईं ओर" if target_pos == POS_RIGHT else "आपके सामने")
            return f"{pos_str} {joined} है। कृपया सावधानी से आगे बढ़ें।"
        if lang == "mr":
            pos_str = "तुमच्या डाव्या बाजूला" if target_pos == POS_LEFT else ("तुमच्या उजव्या बाजूला" if target_pos == POS_RIGHT else "तुमच्या समोर")
            return f"{pos_str} {joined} आहे. कृपया सावधगिरीने पुढे जा."
        loc = "on your left" if target_pos == POS_LEFT else ("on your right" if target_pos == POS_RIGHT else "ahead")
        return f"{joined.capitalize()} detected {loc}. Please proceed carefully."

    def _describe_entire_scene(self, objects: List[Any], lang: str) -> str:
        if not objects:
            return self.phrasebook.format_no_detection_info(lang)

        descriptions = []
        for o in objects[:4]:  # Top 4 most prominent items
            pos = o.position_zone
            name = o.class_info.get_display_name(lang)
            if lang == "hi":
                pos_s = "बाईं ओर" if pos == POS_LEFT else ("दाईं ओर" if pos == POS_RIGHT else "सामने")
                descriptions.append(f"{pos_s} {name}")
            elif lang == "mr":
                pos_s = "डाव्या बाजूला" if pos == POS_LEFT else ("उजव्या बाजूला" if pos == POS_RIGHT else "समोर")
                descriptions.append(f"{pos_s} {name}")
            else:
                loc = "on left" if pos == POS_LEFT else ("on right" if pos == POS_RIGHT else "ahead")
                descriptions.append(f"{name} {loc}")

        summary = "; ".join(descriptions)
        if lang == "hi":
            return f"आसपास की स्थिति: {summary}।"
        if lang == "mr":
            return f"आजूबाजूचा परिसर: {summary}."
        return f"Visible objects: {summary}."

    def _check_classes(self, objects: List[Any], target_classes: set, lang: str) -> str:
        found = [o for o in objects if o.class_name in target_classes]
        if not found:
            sample_info = get_class_info(list(target_classes)[0])
            sample_name = sample_info.get_display_name(lang)
            if lang == "hi":
                return f"मुझे कोई {sample_name} नहीं दिख रही है।"
            if lang == "mr":
                return f"मला कोणतीही {sample_name} दिसत नाही."
            return f"I don't see any {sample_info.get_plural_name('en')} right now."

        top = found[0]
        pos = top.position_zone
        name = top.class_info.get_display_name(lang)

        if lang == "hi":
            pos_str = "बाईं ओर" if pos == POS_LEFT else ("दाईं ओर" if pos == POS_RIGHT else "सामने")
            return f"हाँ, {pos_str} {name} है। कृपया सावधानी से आगे बढ़ें।"
        if lang == "mr":
            pos_str = "डाव्या बाजूला" if pos == POS_LEFT else ("उजव्या बाजूला" if pos == POS_RIGHT else "समोर")
            return f"हो, {pos_str} {name} आहे. कृपया सावधगिरीने पुढे जा."
        loc = "on your left" if pos == POS_LEFT else ("on your right" if pos == POS_RIGHT else "ahead")
        return f"Yes, {name} detected {loc}. Please proceed carefully."

    def _check_category(self, objects: List[Any], categories: set, lang: str) -> str:
        obstacles = [o for o in objects if o.class_info.category in categories or o.class_info.is_danger]
        if not obstacles:
            if lang == "hi":
                return "वर्तमान दृष्टि क्षेत्र में कोई ज्ञात रुकावट नहीं दिख रही है।"
            if lang == "mr":
                return "सध्याच्या दृष्टीक्षेत्रात कोणताही अडथळा दिसत नाही."
            return "No obstacles currently visible in the camera field of view."

        top = obstacles[0]
        pos = top.position_zone
        name = top.class_info.get_display_name(lang)
        if lang == "hi":
            pos_str = "बाईं ओर" if pos == POS_LEFT else ("दाईं ओर" if pos == POS_RIGHT else "सामने")
            return f"हाँ, {pos_str} {name} रुकावट के रूप में मौजूद है।"
        if lang == "mr":
            pos_str = "डाव्या बाजूला" if pos == POS_LEFT else ("उजव्या बाजूला" if pos == POS_RIGHT else "समोर")
            return f"हो, {pos_str} {name} अडथळा म्हणून आहे."
        loc = "on your left" if pos == POS_LEFT else ("on your right" if pos == POS_RIGHT else "ahead")
        return f"Yes, {name} is present {loc}."
