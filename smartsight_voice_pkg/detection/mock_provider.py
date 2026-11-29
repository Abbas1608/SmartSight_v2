"""Mock detection provider with predefined and programmatic simulated scenarios.

Clearly marked as simulated test data.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional
from .schema import BoundingBox, DetectionEvent, RawDetection

# Predefined scenarios for all 17 classes
PREDEFINED_SCENARIOS = [
    "stairs_approach",
    "pothole_hazard",
    "traffic_crossing",
    "indoor_obstacles",
    "sidewalk_stroll",
    "all_17_classes_sweep",
]


class MockDetectionProvider:
    @staticmethod
    def get_single_detection_event(
        class_name: str,
        confidence: float = 0.90,
        position_zone: str = "center",
        is_immediate: bool = False,
    ) -> DetectionEvent:
        """Generate a single simulated detection event."""
        if position_zone == "left":
            x1, x2 = 0.05, 0.35
        elif position_zone == "right":
            x1, x2 = 0.65, 0.95
        else:
            x1, x2 = 0.35, 0.65

        if is_immediate:
            y1, y2 = 0.40, 0.98
        else:
            y1, y2 = 0.25, 0.70

        det = RawDetection(
            class_name=class_name,
            confidence=confidence,
            bbox=BoundingBox(x1, y1, x2, y2),
            track_id=1,
        )
        return DetectionEvent(
            source="simulated",
            timestamp=time.time(),
            frame_id=1,
            detections=[det],
        )

    @staticmethod
    def get_scenario_frames(scenario_name: str) -> List[DetectionEvent]:
        """Generate a chronological sequence of simulated detection frames."""
        events: List[DetectionEvent] = []
        base_t = time.time()

        if scenario_name == "stairs_approach":
            # Descending stairs approaching the user
            boxes = [
                (0.40, 0.30, 0.60, 0.50, 0.85),  # Far
                (0.35, 0.40, 0.65, 0.65, 0.90),  # Medium
                (0.30, 0.50, 0.70, 0.85, 0.94),  # Near
                (0.20, 0.45, 0.80, 0.98, 0.96),  # Immediate
            ]
            for i, (x1, y1, x2, y2, c) in enumerate(boxes):
                events.append(
                    DetectionEvent(
                        source="simulated",
                        timestamp=base_t + (i * 0.8),
                        frame_id=i + 1,
                        detections=[
                            RawDetection(
                                class_name="downstairs",
                                confidence=c,
                                bbox=BoundingBox(x1, y1, x2, y2),
                                track_id=101,
                            )
                        ],
                    )
                )

        elif scenario_name == "pothole_hazard":
            boxes = [
                (0.42, 0.60, 0.58, 0.75, 0.82),  # Medium
                (0.38, 0.70, 0.62, 0.90, 0.91),  # Near
                (0.30, 0.75, 0.70, 0.98, 0.95),  # Immediate
            ]
            for i, (x1, y1, x2, y2, c) in enumerate(boxes):
                events.append(
                    DetectionEvent(
                        source="simulated",
                        timestamp=base_t + (i * 0.8),
                        frame_id=i + 1,
                        detections=[
                            RawDetection(
                                class_name="pothole",
                                confidence=c,
                                bbox=BoundingBox(x1, y1, x2, y2),
                                track_id=202,
                            )
                        ],
                    )
                )

        elif scenario_name == "traffic_crossing":
            # Pedestrian crossing with approaching car and bus
            events.append(
                DetectionEvent(
                    source="simulated",
                    timestamp=base_t,
                    frame_id=1,
                    detections=[
                        RawDetection("zebracrossing", 0.92, BoundingBox(0.2, 0.5, 0.8, 0.9)),
                        RawDetection("car", 0.88, BoundingBox(0.68, 0.4, 0.95, 0.7), track_id=301),
                    ],
                )
            )
            events.append(
                DetectionEvent(
                    source="simulated",
                    timestamp=base_t + 1.0,
                    frame_id=2,
                    detections=[
                        RawDetection("zebracrossing", 0.92, BoundingBox(0.2, 0.5, 0.8, 0.9)),
                        RawDetection("car", 0.93, BoundingBox(0.60, 0.35, 0.98, 0.85), track_id=301),
                        RawDetection("bus", 0.86, BoundingBox(0.05, 0.3, 0.35, 0.7), track_id=302),
                    ],
                )
            )

        elif scenario_name == "indoor_obstacles":
            # Table in front, chair on left, wall on right
            events.append(
                DetectionEvent(
                    source="simulated",
                    timestamp=base_t,
                    frame_id=1,
                    detections=[
                        RawDetection("chair", 0.88, BoundingBox(0.05, 0.3, 0.35, 0.8)),
                        RawDetection("table", 0.91, BoundingBox(0.35, 0.4, 0.65, 0.85)),
                        RawDetection("wall", 0.85, BoundingBox(0.70, 0.2, 0.98, 0.95)),
                    ],
                )
            )

        elif scenario_name == "sidewalk_stroll":
            # Footpath with person and dustbin
            events.append(
                DetectionEvent(
                    source="simulated",
                    timestamp=base_t,
                    frame_id=1,
                    detections=[
                        RawDetection("footpath", 0.94, BoundingBox(0.1, 0.4, 0.9, 0.98)),
                        RawDetection("person", 0.89, BoundingBox(0.40, 0.2, 0.60, 0.85), track_id=401),
                        RawDetection("dustbin", 0.84, BoundingBox(0.70, 0.5, 0.90, 0.8)),
                    ],
                )
            )

        elif scenario_name == "all_17_classes_sweep":
            from multilingual.vocab import MODEL_CLASSES
            frame_counter = 1
            for i, cls_name in enumerate(MODEL_CLASSES):
                # Cycle positions: center, left, right
                zone_idx = i % 3
                if zone_idx == 0:
                    x1, x2 = 0.35, 0.65  # center
                elif zone_idx == 1:
                    x1, x2 = 0.05, 0.35  # left
                else:
                    x1, x2 = 0.65, 0.95  # right

                # Provide 2 consecutive frames per class to confirm detection
                for sub in range(2):
                    events.append(
                        DetectionEvent(
                            source="simulated",
                            timestamp=base_t + ((frame_counter - 1) * 0.8),
                            frame_id=frame_counter,
                            detections=[
                                RawDetection(
                                    class_name=cls_name,
                                    confidence=0.92,
                                    bbox=BoundingBox(x1, 0.35, x2, 0.88),
                                    track_id=500 + i,
                                )
                            ],
                        )
                    )
                    frame_counter += 1

        return events

