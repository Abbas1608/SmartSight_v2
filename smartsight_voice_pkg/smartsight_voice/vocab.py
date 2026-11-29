"""Class vocabulary: how each detector class is spoken and how dangerous it is.

Edit CLASS_INFO / ALIASES so they match YOUR model's label names (COCO names and your
custom CVAT hazard classes from SmarSight_V2.pdf are both covered). Unknown classes still
work: they are spoken using their own name as a normal obstacle.
"""
from __future__ import annotations

import re
from typing import Dict

from .models import ClassInfo

CI = ClassInfo

CLASS_INFO: Dict[str, ClassInfo] = {
    # ---- severity 0: drops and traffic (always allowed to interrupt everything) ----
    "stairs_down":  CI("stairs going down", 0, plural="sets of stairs going down", category="drop", alt="downstairs"),
    "stairs":       CI("stairs", 0, plural="sets of stairs", category="drop"),
    "open_manhole": CI("open manhole", 0, category="drop"),
    "pothole":      CI("pothole", 0, category="drop"),
    "drop_off":     CI("drop-off", 0, category="drop"),
    "car":          CI("car", 0, moving=True, category="vehicle"),
    "bus":          CI("bus", 0, plural="buses", moving=True, category="vehicle"),
    "truck":        CI("truck", 0, moving=True, category="vehicle"),
    "motorcycle":   CI("motorcycle", 0, moving=True, category="vehicle"),
    "auto_rickshaw": CI("auto rickshaw", 0, moving=True, category="vehicle"),
    "vehicle":      CI("vehicle", 0, moving=True, category="vehicle"),
    "train":        CI("train", 0, moving=True, category="vehicle"),
    # ---- severity 1: obstacles ----
    "stairs_up":    CI("stairs going up", 1, plural="sets of stairs going up", category="drop", alt="upstairs"),
    "curb":         CI("curb", 1),
    "speed_breaker": CI("speed breaker", 1),
    "pole":         CI("pole", 1, thin=True),
    "person":       CI("person", 1, plural="people", moving=True, category="person"),
    "bicycle":      CI("bicycle", 1, moving=True, category="vehicle"),
    "dog":          CI("dog", 1, moving=True, category="animal"),
    "cow":          CI("cow", 1, moving=True, category="animal"),
    "cat":          CI("cat", 1, moving=True, category="animal"),
    "animal":       CI("animal", 1, moving=True, category="animal"),
    "table":        CI("table", 1),
    "chair":        CI("chair", 1),
    "bench":        CI("bench", 1, plural="benches"),
    "couch":        CI("couch", 1, plural="couches"),
    "bed":          CI("bed", 1),
    "wall":         CI("wall", 1),
    "glass_door":   CI("glass door", 1),
    "trash_can":    CI("trash can", 1),
    "tree":         CI("tree", 1),
    "barrier":      CI("barrier", 1),
    "bollard":      CI("bollard", 1),
    "fence":        CI("fence", 1, plural="fences"),
    "signboard":    CI("signboard", 1),
    "puddle":       CI("puddle", 1),
    "potted_plant": CI("plant", 1),
    "suitcase":     CI("suitcase", 1, plural="suitcases"),
    # ---- severity 2: information only ----
    "door":         CI("door", 2),
    "traffic_light": CI("traffic light", 2),
    "crosswalk":    CI("pedestrian crossing", 2, category="info"),
    "stop_sign":    CI("stop sign", 2),
    "elevator":     CI("lift", 2),
}

# model label  ->  canonical key above (labels are lower-cased, non-alphanumerics -> "_")
ALIASES: Dict[str, str] = {
    "dining_table": "table", "desk": "table",
    "motorbike": "motorcycle", "scooter": "motorcycle", "two_wheeler": "motorcycle",
    "rickshaw": "auto_rickshaw", "auto": "auto_rickshaw", "tuk_tuk": "auto_rickshaw",
    "downstairs": "stairs_down", "stairs_descending": "stairs_down", "staircase_down": "stairs_down",
    "stair_down": "stairs_down", "stairs_descend": "stairs_down", "descending_stairs": "stairs_down",
    "upstairs": "stairs_up", "stairs_ascending": "stairs_up", "staircase_up": "stairs_up",
    "stair_up": "stairs_up", "stairs_ascend": "stairs_up", "ascending_stairs": "stairs_up",
    "staircase": "stairs", "stair": "stairs", "steps": "stairs",
    "manhole": "open_manhole", "open_drain": "open_manhole", "drain": "open_manhole",
    "pot_hole": "pothole", "hole": "pothole",
    "trash_bin": "trash_can", "garbage_bin": "trash_can", "dustbin": "trash_can", "bin": "trash_can",
    "sofa": "couch", "lamp_post": "pole", "light_pole": "pole", "electric_pole": "pole", "pillar": "pole",
    "plant": "potted_plant", "sign_board": "signboard", "speed_bump": "speed_breaker", "speedbump": "speed_breaker",
    "pedestrian_crossing": "crosswalk", "zebra_crossing": "crosswalk",
    "lift": "elevator", "kerb": "curb", "stoplight": "traffic_light", "bike": "bicycle",
    "people": "person", "pedestrian": "person", "human": "person",
}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def canonical(name: str) -> str:
    key = _NON_ALNUM.sub("_", name.strip().lower()).strip("_")
    return ALIASES.get(key, key)


def info_for(name: str) -> ClassInfo:
    key = canonical(name)
    if key in CLASS_INFO:
        return CLASS_INFO[key]
    spoken = key.replace("_", " ") or "object"
    return ClassInfo(spoken, 1)
