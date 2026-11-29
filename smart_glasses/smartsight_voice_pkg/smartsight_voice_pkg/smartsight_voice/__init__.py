"""SmartSight voice assistant: ML detections -> natural English alerts -> speech in the earphones."""
from .app import VoiceAssistant
from .config import DEFAULTS, load_config
from .models import Detection, Utterance

__all__ = ["VoiceAssistant", "Detection", "Utterance", "load_config", "DEFAULTS"]
__version__ = "0.1.0"
