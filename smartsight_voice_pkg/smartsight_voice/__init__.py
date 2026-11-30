"""SmartSight Multilingual AI Voice Assistant Package."""
from .app import VoiceAssistant

try:
    from smart_sight import SmartSightVoiceAssistant
except ImportError:
    SmartSightVoiceAssistant = None

__all__ = ["VoiceAssistant", "SmartSightVoiceAssistant"]
__version__ = "2.0.0"
