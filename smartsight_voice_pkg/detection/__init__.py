"""Smart Sight Detection Ingestion & Scene Understanding Layer."""
from .schema import DetectionEvent, RawDetection, BoundingBox, validate_detection_dict
from .adapter import DetectionAdapter, ProcessedObject
from .scene_memory import SceneMemory
from .mock_provider import MockDetectionProvider, PREDEFINED_SCENARIOS
from .json_provider import JsonDetectionProvider

__all__ = [
    "DetectionEvent",
    "RawDetection",
    "BoundingBox",
    "validate_detection_dict",
    "DetectionAdapter",
    "ProcessedObject",
    "SceneMemory",
    "MockDetectionProvider",
    "PREDEFINED_SCENARIOS",
    "JsonDetectionProvider",
]

