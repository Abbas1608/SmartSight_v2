"""End-to-End Integration Tests for Smart Sight Voice Assistant."""
import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from smart_sight import SmartSightVoiceAssistant
from detection.schema import BoundingBox, DetectionEvent, RawDetection
from speech.tts import DryRunTTS


def test_e2e_detection_to_query():
    tts = DryRunTTS()
    va = SmartSightVoiceAssistant(tts=tts)
    # Ensure fresh initial state for integration test
    va.language_manager.set_auto_mode()
    va.language_manager.active_language = "en"
    va.start(greet=False)

    try:
        # 1. Initially scene is empty -> ask should return no detection info in English
        turn0 = va.ask("What is in front of me?")
        assert "don't have current detection information" in turn0.response_text.lower()

        # 2. Feed simulated downstairs detection in center view
        evt1 = DetectionEvent(
            source="simulated",
            frame_id=1,
            detections=[
                RawDetection("downstairs", 0.94, BoundingBox(0.35, 0.40, 0.65, 0.95))
            ],
        )
        alerts = va.update(evt1)
        # Feed second frame to confirm
        evt2 = DetectionEvent(
            source="simulated",
            frame_id=2,
            detections=[
                RawDetection("downstairs", 0.95, BoundingBox(0.35, 0.40, 0.65, 0.95))
            ],
        )
        alerts2 = va.update(evt2)
        assert len(alerts2) >= 1
        assert alerts2[0].obj.class_name == "downstairs"
        assert alerts2[0].priority == 0  # P0 danger!

        # 3. Query the assistant about what is ahead in English
        turn_en = va.ask("What is in front of me?")
        assert "stairs going down" in turn_en.response_text.lower()

        # 4. Query in Hindi
        turn_hi = va.ask("मेरे सामने क्या है?")
        assert "सीढ़ियाँ" in turn_hi.response_text

        # 5. Query in Marathi
        turn_mr = va.ask("माझ्या समोर काय आहे?")
        assert "पायऱ्या" in turn_mr.response_text

        # 6. Test specific question: "Are there any stairs?"
        turn_q = va.ask("Are there any stairs ahead?")
        assert "yes" in turn_q.response_text.lower()
        assert "stairs going down" in turn_q.response_text.lower()

        # 7. Test specific question for absent object: "Is there a person?"
        turn_p = va.ask("Is there a person on my left?")
        assert "don't see" in turn_p.response_text.lower()

        # 8. Test voice language switching
        turn_switch = va.ask("Switch to Hindi")
        assert va.language_manager.active_language == "hi"
        assert "हिंदी" in turn_switch.response_text

        # Subsequent query while locked to Hindi should respond in Hindi
        turn_locked = va.ask("What is in front of me?")
        assert "सीढ़ियाँ" in turn_locked.response_text

    finally:
        va.stop()
