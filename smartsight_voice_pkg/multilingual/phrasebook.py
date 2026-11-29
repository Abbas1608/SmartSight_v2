"""Multilingual Phrase Engine for Smart Sight.

Generates grammatically natural spoken sentences in English, Hindi, and Marathi
for all 17 classes across positions, proximity tiers, and event types.
"""
from __future__ import annotations

from typing import Dict, List, Optional
from .vocab import ClassInfo, get_class_info

# Position identifiers: -1 = left, 0 = center/front, 1 = right
POS_LEFT = -1
POS_CENTER = 0
POS_RIGHT = 1


class PhraseBook:
    def __init__(self, default_lang: str = "en"):
        self.default_lang = default_lang

    # -------------------------------------------------------------------------
    # Core Automatic Alerts
    # -------------------------------------------------------------------------
    def format_alert(
        self,
        cls_info: ClassInfo,
        position: int = POS_CENTER,
        is_immediate: bool = False,
        count: int = 1,
        lang: Optional[str] = None,
    ) -> str:
        """Generate automatic obstacle announcement for an alert event."""
        l = lang or self.default_lang
        name = cls_info.get_plural_name(l) if count > 1 else cls_info.get_display_name(l)

        if l == "hi":
            return self._format_alert_hi(cls_info, name, position, is_immediate, count)
        elif l == "mr":
            return self._format_alert_mr(cls_info, name, position, is_immediate, count)
        else:
            return self._format_alert_en(cls_info, name, position, is_immediate, count)

    def _format_alert_en(
        self, cls: ClassInfo, name: str, pos: int, imm: bool, count: int
    ) -> str:
        prefix = f"{count} " if count > 1 else ""
        item = f"{prefix}{name}"

        # Position text
        if pos == POS_LEFT:
            loc = "on your left"
        elif pos == POS_RIGHT:
            loc = "on your right"
        else:
            loc = "ahead"

        # 1. Critical drop / fall hazards (stairs, potholes)
        if cls.name in ("downstairs", "upstairs"):
            if imm:
                return f"Stop! {item.capitalize()} ahead. Please proceed carefully."
            return f"{item.capitalize()} detected ahead. Please proceed carefully."

        if cls.name == "pothole":
            if imm:
                return f"Stop! Pothole detected ahead. Please watch your step and proceed carefully."
            return f"Caution, pothole detected ahead. Please proceed carefully."

        # 2. Moving vehicular hazards
        if cls.category == "vehicle" or cls.name in ("car", "bus", "truck", "two_wheeler"):
            if imm:
                return f"Stop! {item.capitalize()} {loc}. Please pause and proceed carefully."
            return f"Caution! {item.capitalize()} {loc}. Please proceed carefully."

        # 3. Pedestrian
        if cls.name == "person":
            if imm:
                return f"Caution, person directly {loc}. Please proceed carefully."
            return f"Person detected {loc}. Please proceed carefully."

        # 4. Physical obstacles (chair, table, dustbin, tree, random object)
        if cls.category == "obstacle" or cls.name in ("chair", "table", "dustbin", "tree", "animal", "random_object"):
            if imm:
                return f"Stop! Obstacle ahead: {item} {loc}. Please proceed carefully."
            return f"{item.capitalize()} detected {loc}. Please proceed carefully."

        # 5. Infrastructure boundaries (wall, road divider, streetlight)
        if cls.name in ("wall", "road_divider", "streetlight"):
            return f"{item.capitalize()} detected {loc}. Please keep clear and proceed carefully."

        # 6. Wayfinding & safe pedestrian paths (zebracrossing, footpath, bus stop)
        if cls.name in ("zebracrossing", "footpath", "bus_stop"):
            return f"{item.capitalize()} detected {loc}. Safe path available."

        return f"{item.capitalize()} detected {loc}. Please proceed carefully."

    def _format_alert_hi(
        self, cls: ClassInfo, name: str, pos: int, imm: bool, count: int
    ) -> str:
        num_str = f"{count} " if count > 1 else ""
        item = f"{num_str}{name}"

        if pos == POS_LEFT:
            loc = "आपकी बाईं ओर"
        elif pos == POS_RIGHT:
            loc = "आपकी दाईं ओर"
        else:
            loc = "आपके सामने"

        # 1. Stairs & Potholes
        if cls.name == "downstairs":
            if imm:
                return "रुकिए! सामने नीचे उतरने वाली सीढ़ियाँ हैं। कृपया सावधानी से आगे बढ़ें।"
            return "आपके सामने नीचे उतरने वाली सीढ़ियाँ हैं। कृपया सावधानी से आगे बढ़ें।"

        if cls.name == "upstairs":
            if imm:
                return "रुकिए! सामने ऊपर जाने वाली सीढ़ियाँ हैं। कृपया सावधानी से आगे बढ़ें।"
            return "आपके सामने ऊपर जाने वाली सीढ़ियाँ हैं। कृपया सावधानी से आगे बढ़ें।"

        if cls.name == "pothole":
            if imm:
                return "रुकिए! सामने गड्ढा है। कृपया संभलकर कदम रखें और सावधानी से आगे बढ़ें।"
            return "सावधान! आपके सामने गड्ढा है। कृपया सावधानी से आगे बढ़ें।"

        # 2. Vehicles
        if cls.category == "vehicle" or cls.name in ("car", "bus", "truck", "two_wheeler"):
            if imm:
                return f"रुकिए! {loc} {item} आ रहा है। कृपया सावधानी से आगे बढ़ें।"
            return f"सावधान! {loc} {item} है। कृपया सावधानी से आगे बढ़ें।"

        # 3. Pedestrian
        if cls.name == "person":
            return f"{loc} व्यक्ति मौजूद है। कृपया सावधानी से आगे बढ़ें।"

        # 4. Obstacles
        if cls.category == "obstacle" or cls.name in ("chair", "table", "dustbin", "tree", "animal", "random_object"):
            if imm:
                return f"रुकिए! {loc} रुकावट के रूप में {item} है। कृपया सावधानी से आगे बढ़ें।"
            return f"{loc} {item} है। कृपया सावधानी से आगे बढ़ें।"

        # 5. Infrastructure (wall, divider, streetlight)
        if cls.name in ("wall", "road_divider", "streetlight"):
            return f"{loc} {item} है। कृपया बचकर सावधानी से आगे बढ़ें।"

        # 6. Wayfinding
        if cls.name in ("zebracrossing", "footpath", "bus_stop"):
            return f"{loc} {item} है। सुरक्षित मार्ग उपलब्ध है।"

        return f"{loc} {item} है। कृपया सावधानी से आगे बढ़ें।"

    def _format_alert_mr(
        self, cls: ClassInfo, name: str, pos: int, imm: bool, count: int
    ) -> str:
        num_str = f"{count} " if count > 1 else ""
        item = f"{num_str}{name}"

        if pos == POS_LEFT:
            loc = "तुमच्या डाव्या बाजूला"
        elif pos == POS_RIGHT:
            loc = "तुमच्या उजव्या बाजूला"
        else:
            loc = "तुमच्या समोर"

        # 1. Stairs & Potholes
        if cls.name == "downstairs":
            if imm:
                return "थांबा! समोर खाली उतरणाऱ्या पायऱ्या आहेत. कृपया सावधगिरीने पुढे जा."
            return "तुमच्या समोर खाली उतरणाऱ्या पायऱ्या आहेत. कृपया सावधगिरीने पुढे जा."

        if cls.name == "upstairs":
            if imm:
                return "थांबा! समोर वर जाणाऱ्या पायऱ्या आहेत. कृपया सावधगिरीने पुढे जा."
            return "तुमच्या समोर वर जाणाऱ्या पायऱ्या आहेत. कृपया सावधगिरीने पुढे जा."

        if cls.name == "pothole":
            if imm:
                return "थांबा! समोर खड्डा आहे. कृपया जपून पाऊल टाका आणि सावधगिरीने पुढे जा."
            return "सावधान! तुमच्या समोर खड्डा आहे. कृपया सावधगिरीने पुढे जा."

        # 2. Vehicles
        if cls.category == "vehicle" or cls.name in ("car", "bus", "truck", "two_wheeler"):
            if imm:
                return f"थांबा! {loc} {item} येत आहे. कृपया सावधगिरीने पुढे जा."
            return f"सावध रहा! {loc} {item} आहे. कृपया सावधगिरीने पुढे जा."

        # 3. Pedestrian
        if cls.name == "person":
            return f"{loc} व्यक्ती आहे. कृपया सावधगिरीने पुढे जा."

        # 4. Obstacles
        if cls.category == "obstacle" or cls.name in ("chair", "table", "dustbin", "tree", "animal", "random_object"):
            if imm:
                return f"थांबा! {loc} अडथळा म्हणून {item} आहे. कृपया सावधगिरीने पुढे जा."
            return f"{loc} {item} आहे. कृपया सावधगिरीने पुढे जा."

        # 5. Infrastructure (wall, divider, streetlight)
        if cls.name in ("wall", "road_divider", "streetlight"):
            return f"{loc} {item} आहे. कृपया अंतर ठेवून सावधगिरीने पुढे जा."

        # 6. Wayfinding
        if cls.name in ("zebracrossing", "footpath", "bus_stop"):
            return f"{loc} {item} आहे. चालण्यासाठी सुरक्षित मार्ग उपलब्ध आहे."

        return f"{loc} {item} आहे. कृपया सावधगिरीने पुढे जा."

    # -------------------------------------------------------------------------
    # System & Status Announcements
    # -------------------------------------------------------------------------
    def format_no_detection_info(self, lang: Optional[str] = None) -> str:
        l = lang or self.default_lang
        if l == "hi":
            return "मुझे अभी आसपास की जानकारी उपलब्ध नहीं है।"
        if l == "mr":
            return "मला सध्या आजूबाजूची माहिती उपलब्ध नाही."
        return "I don't have current detection information."

    def format_language_switched(self, target_lang: str) -> str:
        if target_lang == "hi":
            return "भाषा बदलकर हिंदी कर दी गई है।"
        if target_lang == "mr":
            return "भाषा बदलून मराठी करण्यात आली आहे."
        return "Language switched to English."

    def format_auto_language_set(self, lang: Optional[str] = None) -> str:
        l = lang or self.default_lang
        if l == "hi":
            return "ऑटोमैटिक भाषा मोड चालू कर दिया गया है।"
        if l == "mr":
            return "ऑटोमॅटिक भाषा मोड सुरू करण्यात आला आहे."
        return "Automatic language mode enabled."

    def format_startup(self, lang: Optional[str] = None) -> str:
        l = lang or self.default_lang
        if l == "hi":
            return "स्मार्ट साइट तैयार है।"
        if l == "mr":
            return "स्मार्ट साईट सज्ज आहे."
        return "Smart Sight ready."

