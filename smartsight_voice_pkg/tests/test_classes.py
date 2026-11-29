"""Tests for all 17 classes across English, Hindi, and Marathi."""
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from multilingual.vocab import MODEL_CLASSES, CLASS_VOCABULARY, DANGER_CLASSES, IGNORE_CLASSES, get_class_info
from multilingual.phrasebook import PhraseBook, POS_CENTER, POS_LEFT, POS_RIGHT


def test_17_classes_count_and_keys():
    assert len(MODEL_CLASSES) == 17
    assert len(CLASS_VOCABULARY) == 17
    for cls_name in MODEL_CLASSES:
        assert cls_name in CLASS_VOCABULARY
        info = get_class_info(cls_name)
        assert info.name == cls_name
        assert len(info.en_name) > 0
        assert len(info.hi_name) > 0
        assert len(info.mr_name) > 0


def test_danger_and_ignore_classes():
    expected_danger = {"downstairs", "upstairs", "pothole", "car", "truck", "bus"}
    expected_ignore = {"streetlight", "two_wheeler", "animal"}

    assert DANGER_CLASSES == expected_danger
    assert IGNORE_CLASSES == expected_ignore

    for d in expected_danger:
        assert get_class_info(d).is_danger is True
        assert get_class_info(d).severity == 0

    for ign in expected_ignore:
        assert get_class_info(ign).is_ignored_by_default is True


@pytest.mark.parametrize("lang", ["en", "hi", "mr"])
def test_all_17_classes_phrase_generation(lang):
    pb = PhraseBook()
    for cls_name in MODEL_CLASSES:
        info = get_class_info(cls_name)
        # Test center
        alert_c = pb.format_alert(info, position=POS_CENTER, lang=lang)
        assert len(alert_c) > 0
        assert isinstance(alert_c, str)

        # Test left
        alert_l = pb.format_alert(info, position=POS_LEFT, lang=lang)
        assert len(alert_l) > 0

        # Test right
        alert_r = pb.format_alert(info, position=POS_RIGHT, lang=lang)
        assert len(alert_r) > 0


def test_stairs_down_phrasing():
    pb = PhraseBook()
    info = get_class_info("downstairs")

    en = pb.format_alert(info, position=POS_CENTER, lang="en")
    assert "stairs going down" in en.lower()

    hi = pb.format_alert(info, position=POS_CENTER, lang="hi")
    assert "नीचे उतरने वाली सीढ़ियाँ" in hi

    mr = pb.format_alert(info, position=POS_CENTER, lang="mr")
    assert "खाली उतरणाऱ्या पायऱ्या" in mr

