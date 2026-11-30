"""Persistent language state manager (AUTO vs LOCKED modes)."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

_PKG_DIR = Path(__file__).resolve().parent.parent


class LanguageManager:
    def __init__(
        self,
        config_path: Optional[str] = None,
        default_lang: str = "en",
        default_mode: str = "auto",
    ):
        if config_path is None:
            self.config_path = str(_PKG_DIR / "config" / "language_config.json")
        else:
            p = Path(config_path)
            if not p.is_absolute() and not p.exists() and (_PKG_DIR / p).exists():
                self.config_path = str(_PKG_DIR / p)
            else:
                self.config_path = str(p)
        self._lock = threading.Lock()
        self.active_language = default_lang
        self.mode = default_mode  # "auto" or "locked"
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.active_language = data.get("active_language", self.active_language)
                    self.mode = data.get("mode", self.mode)
            except Exception:
                pass

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.config_path) or ".", exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "active_language": self.active_language,
                        "mode": self.mode,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                    f,
                    indent=2,
                )
        except Exception:
            pass

    def get_effective_language(self, detected_lang: Optional[str] = None) -> str:
        """Return the language to respond in based on user query language."""
        with self._lock:
            # If assistant is locked to a specific language, always use active language
            if self.mode == "locked":
                return self.active_language
            # In auto mode, use user's detected language if supported
            if detected_lang in ("en", "hi", "mr"):
                return detected_lang
            return self.active_language

    def set_locked_language(self, lang: str) -> bool:
        """Lock assistant to a specific language."""
        if lang not in ("en", "hi", "mr"):
            return False
        with self._lock:
            self.active_language = lang
            self.mode = "locked"
            self._save()
        return True

    def set_auto_mode(self) -> None:
        """Return to auto language detection mode."""
        with self._lock:
            self.mode = "auto"
            self._save()

