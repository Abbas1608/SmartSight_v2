"""Tests for LanguageManager, AUTO mode, LOCKED mode, and persistence."""
import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from assistant.language_manager import LanguageManager


def test_language_persistence():
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        path = tmp.name

    try:
        # Create manager and switch language
        lm1 = LanguageManager(config_path=path, default_lang="en", default_mode="auto")
        assert lm1.active_language == "en"
        assert lm1.mode == "auto"

        # Switch to Hindi locked
        lm1.set_locked_language("hi")
        assert lm1.active_language == "hi"
        assert lm1.mode == "locked"

        # Create new instance pointing to same file -> Must persist
        lm2 = LanguageManager(config_path=path)
        assert lm2.active_language == "hi"
        assert lm2.mode == "locked"
        # While locked to Hindi, effective language is always Hindi regardless of query language
        assert lm2.get_effective_language(detected_lang="en") == "hi"
        assert lm2.get_effective_language(detected_lang="mr") == "hi"
        assert lm2.get_effective_language(detected_lang="hi") == "hi"

        # Test AUTO mode behavior
        lm2.set_auto_mode()
        assert lm2.mode == "auto"
        # When user speaks Marathi in auto mode, effective language becomes Marathi
        assert lm2.get_effective_language(detected_lang="mr") == "mr"
        # When user speaks English in auto mode, effective language becomes English
        assert lm2.get_effective_language(detected_lang="en") == "en"
    finally:
        if os.path.exists(path):
            os.remove(path)

