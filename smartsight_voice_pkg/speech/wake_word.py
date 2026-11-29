"""Wake-word interface for 'Hey Smart Sight!'."""
from __future__ import annotations

import re
from typing import Callable, Optional


class WakeWordDetector:
    def __init__(
        self,
        wake_phrase: str = "hey smart sight",
        on_detected: Optional[Callable[[], None]] = None,
    ):
        self.wake_phrase = wake_phrase.lower()
        self.on_detected = on_detected or (lambda: None)
        self.pattern = re.compile(
            r"\b(hey smart sight|smart sight|hey smartsite|smartsite|hey smart side|smart side|"
            r"हे स्मार्ट साइट|स्मार्ट साइट|हे स्मार्ट साईट|स्मार्ट साईट)\b",
            re.IGNORECASE,
        )

    def check_text(self, text: str) -> bool:
        """Check if wake word exists in transcribed string."""
        if self.pattern.search(text):
            self.on_detected()
            return True
        return False

    def strip_wake_word(self, text: str) -> str:
        """Strip the wake word prefix from the user query."""
        cleaned = self.pattern.sub("", text).strip()
        # Remove any leading punctuation
        return re.sub(r"^[,.\-?! ]+", "", cleaned).strip()

