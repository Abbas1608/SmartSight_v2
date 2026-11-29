"""Tests for Multilingual Intent Router across English, Hindi, and Marathi."""
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from assistant.intent_router import IntentRouter


def test_english_intents():
    router = IntentRouter()

    m1 = router.route("What is in front of me?")
    assert m1.intent == "describe_ahead"
    assert m1.detected_language == "en"

    m2 = router.route("Are there any stairs ahead?")
    assert m2.intent == "check_stairs"

    m3 = router.route("Is there a person on my left?")
    assert m3.intent == "check_people"

    m4 = router.route("What's on my right?")
    assert m4.intent == "check_right"

    m5 = router.route("Switch to Hindi")
    assert m5.intent == "switch_language"
    assert m5.params.get("target_language") == "hi"


def test_hindi_intents():
    router = IntentRouter()

    m1 = router.route("मेरे सामने क्या है?")
    assert m1.intent == "describe_ahead"
    assert m1.detected_language == "hi"

    m2 = router.route("क्या आगे सीढ़ियाँ हैं?")
    assert m2.intent == "check_stairs"
    assert m2.detected_language == "hi"

    m3 = router.route("क्या आगे गड्ढा है?")
    assert m3.intent == "check_potholes"
    assert m3.detected_language == "hi"

    m4 = router.route("मराठी में बात करो")
    assert m4.intent == "switch_language"
    assert m4.params.get("target_language") == "mr"


def test_marathi_intents():
    router = IntentRouter()

    m1 = router.route("माझ्या समोर काय आहे?")
    assert m1.intent == "describe_ahead"
    assert m1.detected_language == "mr"

    m2 = router.route("पुढे पायऱ्या आहेत का?")
    assert m2.intent == "check_stairs"
    assert m2.detected_language == "mr"

    m3 = router.route("डाव्या बाजूला काय आहे?")
    assert m3.intent == "check_left"
    assert m3.detected_language == "mr"

    m4 = router.route("मराठीमध्ये बोल")
    assert m4.intent == "switch_language"
    assert m4.params.get("target_language") == "mr"

