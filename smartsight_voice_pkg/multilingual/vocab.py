"""Centralized 17-class vocabulary for Smart Sight YOLOv8n model.

Authoritative reference:
  - config/labels.txt
  - config/model_config.json
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

# The 17 classes from the trained YOLOv8n model in exact order
MODEL_CLASSES: List[str] = [
    "animal",
    "bus",
    "car",
    "chair",
    "downstairs",
    "dustbin",
    "footpath",
    "person",
    "pothole",
    "road_divider",
    "streetlight",
    "table",
    "truck",
    "two_wheeler",
    "upstairs",
    "wall",
    "zebracrossing",
]

DANGER_CLASSES: Set[str] = {
    "downstairs",
    "upstairs",
    "pothole",
    "car",
    "truck",
    "bus",
}

IGNORE_CLASSES: Set[str] = {
    "streetlight",
    "two_wheeler",
    "animal",
}

PER_CLASS_THRESHOLDS: Dict[str, float] = {
    "downstairs": 0.25,
    "upstairs": 0.25,
    "pothole": 0.25,
    "car": 0.25,
    "truck": 0.25,
    "bus": 0.25,
    "road_divider": 0.30,
    "person": 0.35,
}
DEFAULT_CONF: float = 0.40
MIN_CONF: float = 0.25


@dataclass(frozen=True)
class ClassInfo:
    class_id: int
    name: str                   # Canonical model identifier (e.g. "downstairs")
    en_name: str                # English spoken name (e.g. "stairs going down")
    hi_name: str                # Hindi spoken name (e.g. "नीचे उतरने वाली सीढ़ियाँ")
    mr_name: str                # Marathi spoken name (e.g. "खाली उतरणाऱ्या पायऱ्या")
    en_plural: str
    hi_plural: str
    mr_plural: str
    severity: int               # 0 = Critical hazard (P0), 1 = Obstacle (P1), 2 = Informational (P2/P3)
    category: str               # "hazard", "vehicle", "obstacle", "pedestrian", "infrastructure"
    is_danger: bool
    is_ignored_by_default: bool
    min_confidence: float

    def get_display_name(self, lang: str = "en") -> str:
        if lang == "hi":
            return self.hi_name
        if lang == "mr":
            return self.mr_name
        return self.en_name

    def get_plural_name(self, lang: str = "en") -> str:
        if lang == "hi":
            return self.hi_plural
        if lang == "mr":
            return self.mr_plural
        return self.en_plural


# Comprehensive 17-class vocabulary mapping
CLASS_VOCABULARY: Dict[str, ClassInfo] = {
    "animal": ClassInfo(
        class_id=0,
        name="animal",
        en_name="animal",
        hi_name="जानवर",
        mr_name="प्राणी",
        en_plural="animals",
        hi_plural="जानवर",
        mr_plural="प्राणी",
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=True,
        min_confidence=DEFAULT_CONF,
    ),
    "bus": ClassInfo(
        class_id=1,
        name="bus",
        en_name="bus",
        hi_name="बस",
        mr_name="बस",
        en_plural="buses",
        hi_plural="बसें",
        mr_plural="बसेस",
        severity=0,
        category="vehicle",
        is_danger=True,
        is_ignored_by_default=False,
        min_confidence=0.25,
    ),
    "car": ClassInfo(
        class_id=2,
        name="car",
        en_name="car",
        hi_name="कार",
        mr_name="गाडी",
        en_plural="cars",
        hi_plural="कारें",
        mr_plural="गाड्या",
        severity=0,
        category="vehicle",
        is_danger=True,
        is_ignored_by_default=False,
        min_confidence=0.25,
    ),
    "chair": ClassInfo(
        class_id=3,
        name="chair",
        en_name="chair",
        hi_name="कुर्सी",
        mr_name="खुर्ची",
        en_plural="chairs",
        hi_plural="कुर्सियाँ",
        mr_plural="खुर्च्या",
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
    "downstairs": ClassInfo(
        class_id=4,
        name="downstairs",
        en_name="stairs going down",
        hi_name="नीचे उतरने वाली सीढ़ियाँ",
        mr_name="खाली उतरणाऱ्या पायऱ्या",
        en_plural="sets of stairs going down",
        hi_plural="नीचे उतरने वाली सीढ़ियाँ",
        mr_plural="खाली उतरणाऱ्या पायऱ्या",
        severity=0,
        category="hazard",
        is_danger=True,
        is_ignored_by_default=False,
        min_confidence=0.25,
    ),
    "dustbin": ClassInfo(
        class_id=5,
        name="dustbin",
        en_name="dustbin",
        hi_name="कूड़ेदान",
        mr_name="कचरापेटी",
        en_plural="dustbins",
        hi_plural="कूड़ेदान",
        mr_plural="कचरापेट्या",
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
    "footpath": ClassInfo(
        class_id=6,
        name="footpath",
        en_name="footpath",
        hi_name="फुटपाथ",
        mr_name="पदपथ",
        en_plural="footpaths",
        hi_plural="फुटपाथ",
        mr_plural="पदपथ",
        severity=2,
        category="infrastructure",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
    "person": ClassInfo(
        class_id=7,
        name="person",
        en_name="person",
        hi_name="व्यक्ति",
        mr_name="व्यक्ती",
        en_plural="people",
        hi_plural="लोग",
        mr_plural="माणसे",
        severity=1,
        category="pedestrian",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=0.35,
    ),
    "pothole": ClassInfo(
        class_id=8,
        name="pothole",
        en_name="pothole",
        hi_name="गड्ढा",
        mr_name="खड्डा",
        en_plural="potholes",
        hi_plural="गड्ढे",
        mr_plural="खड्डे",
        severity=0,
        category="hazard",
        is_danger=True,
        is_ignored_by_default=False,
        min_confidence=0.25,
    ),
    "road_divider": ClassInfo(
        class_id=9,
        name="road_divider",
        en_name="road divider",
        hi_name="सड़क विभाजक",
        mr_name="रस्ता दुभाजक",
        en_plural="road dividers",
        hi_plural="सड़क विभाजक",
        mr_plural="रस्ता दुभाजक",
        severity=1,
        category="infrastructure",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=0.30,
    ),
    "streetlight": ClassInfo(
        class_id=10,
        name="streetlight",
        en_name="streetlight",
        hi_name="स्ट्रीट लाइट",
        mr_name="पथदिवा",
        en_plural="streetlights",
        hi_plural="स्ट्रीट लाइटें",
        mr_plural="पथदिवे",
        severity=1,
        category="infrastructure",
        is_danger=False,
        is_ignored_by_default=True,
        min_confidence=DEFAULT_CONF,
    ),
    "table": ClassInfo(
        class_id=11,
        name="table",
        en_name="table",
        hi_name="मेज",
        mr_name="टेबल",
        en_plural="tables",
        hi_plural="मेज़ें",
        mr_plural="टेबल्स",
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
    "truck": ClassInfo(
        class_id=12,
        name="truck",
        en_name="truck",
        hi_name="ट्रक",
        mr_name="ट्रक",
        en_plural="trucks",
        hi_plural="ट्रक",
        mr_plural="ट्रक्स",
        severity=0,
        category="vehicle",
        is_danger=True,
        is_ignored_by_default=False,
        min_confidence=0.25,
    ),
    "two_wheeler": ClassInfo(
        class_id=13,
        name="two_wheeler",
        en_name="two-wheeler",
        hi_name="दोपहिया वाहन",
        mr_name="दुचाकी",
        en_plural="two-wheelers",
        hi_plural="दोपहिया वाहन",
        mr_plural="दुचाकी वाहने",
        severity=0,
        category="vehicle",
        is_danger=False,
        is_ignored_by_default=True,
        min_confidence=DEFAULT_CONF,
    ),
    "upstairs": ClassInfo(
        class_id=14,
        name="upstairs",
        en_name="stairs going up",
        hi_name="ऊपर जाने वाली सीढ़ियाँ",
        mr_name="वर जाणाऱ्या पायऱ्या",
        en_plural="sets of stairs going up",
        hi_plural="ऊपर जाने वाली सीढ़ियाँ",
        mr_plural="वर जाणाऱ्या पायऱ्या",
        severity=0,
        category="hazard",
        is_danger=True,
        is_ignored_by_default=False,
        min_confidence=0.25,
    ),
    "wall": ClassInfo(
        class_id=15,
        name="wall",
        en_name="wall",
        hi_name="दीवार",
        mr_name="भिंत",
        en_plural="walls",
        hi_plural="दीवारें",
        mr_plural="भिंती",
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
    "zebracrossing": ClassInfo(
        class_id=16,
        name="zebracrossing",
        en_name="zebra crossing",
        hi_name="ज़ेब्रा क्रॉसिंग",
        mr_name="झेब्रा क्रॉसिंग",
        en_plural="zebra crossings",
        hi_plural="ज़ेब्रा क्रॉसिंग",
        mr_plural="झेब्रा क्रॉसिंग",
        severity=2,
        category="infrastructure",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
}

# Supplementary classes from dataset documentation
SUPPLEMENTARY_VOCABULARY: Dict[str, ClassInfo] = {
    "tree": ClassInfo(
        class_id=17,
        name="tree",
        en_name="tree",
        hi_name="पेड़",
        mr_name="झाड",
        en_plural="trees",
        hi_plural="पेड़",
        mr_plural="झाडे",
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
    "bus_stop": ClassInfo(
        class_id=18,
        name="bus_stop",
        en_name="bus stop",
        hi_name="बस स्टॉप",
        mr_name="बस थांबा",
        en_plural="bus stops",
        hi_plural="बस स्टॉप",
        mr_plural="बस थांबे",
        severity=2,
        category="infrastructure",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
    "random_object": ClassInfo(
        class_id=19,
        name="random_object",
        en_name="object",
        hi_name="वस्तु",
        mr_name="वस्तू",
        en_plural="objects",
        hi_plural="वस्तुएँ",
        mr_plural="वस्तू",
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    ),
}

# Aliases to accommodate alternative spellings from external callers
CLASS_ALIASES: Dict[str, str] = {
    "stairs_down": "downstairs",
    "stairs-down": "downstairs",
    "stairs_descending": "downstairs",
    "descending_stairs": "downstairs",
    "stairs_up": "upstairs",
    "stairs-up": "upstairs",
    "stairs_ascending": "upstairs",
    "ascending_stairs": "upstairs",
    "stairs": "downstairs",
    "zebra_crossing": "zebracrossing",
    "zebra-crossing": "zebracrossing",
    "crosswalk": "zebracrossing",
    "road_crossing": "zebracrossing",
    "road-crossing": "zebracrossing",
    "road_potholes": "pothole",
    "road-potholes": "pothole",
    "road-divider": "road_divider",
    "divider": "road_divider",
    "two-wheeler": "two_wheeler",
    "twowheeler": "two_wheeler",
    "2_wheeler": "two_wheeler",
    "2_wheeler_vehicle": "two_wheeler",
    "motorcycle": "two_wheeler",
    "scooter": "two_wheeler",
    "bike": "two_wheeler",
    "potholes": "pothole",
    "pot_hole": "pothole",
    "street-light": "streetlight",
    "street_light": "streetlight",
    "street_pole": "streetlight",
    "pole": "streetlight",
    "footpath_side": "footpath",
    "sidewalk": "footpath",
    "vehicle": "car",
    "busstop": "bus_stop",
    "bus_stop": "bus_stop",
    "trees": "tree",
    "random": "random_object",
    "random_object": "random_object",
    "obstacle": "random_object",
    "trash_can": "dustbin",
    "trashcan": "dustbin",
    "garbage_bin": "dustbin",
    "human": "person",
    "pedestrian": "person",
    "people": "person",
    "dining_table": "table",
    "desk": "table",
}


def normalize_class_name(raw_name: str) -> str:
    """Normalize input class string to authoritative 17-class key."""
    if not raw_name:
        return "table"
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", raw_name.strip().lower()).strip("_")
    return CLASS_ALIASES.get(cleaned, cleaned)


def get_class_info(name: str) -> ClassInfo:
    """Retrieve metadata for class name, with fallback for novel/unknown items."""
    key = normalize_class_name(name)
    if key in CLASS_VOCABULARY:
        return CLASS_VOCABULARY[key]
    if key in SUPPLEMENTARY_VOCABULARY:
        return SUPPLEMENTARY_VOCABULARY[key]
    # Fallback for novel classes
    display = key.replace("_", " ")
    return ClassInfo(
        class_id=999,
        name=key,
        en_name=display,
        hi_name=display,
        mr_name=display,
        en_plural=display + "s",
        hi_plural=display,
        mr_plural=display,
        severity=1,
        category="obstacle",
        is_danger=False,
        is_ignored_by_default=False,
        min_confidence=DEFAULT_CONF,
    )

