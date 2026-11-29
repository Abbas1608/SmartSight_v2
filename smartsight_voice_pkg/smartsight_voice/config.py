"""Configuration: defaults + optional config.yaml (deep-merged)."""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, Optional

DEFAULTS: Dict[str, Any] = {
    "camera": {
        "hfov_deg": 54.0,        # OV5647 V1.3 horizontal FOV is ~54 deg (check your lens)
        "ahead_deg": 6.0,        # |angle| below this -> "in front"
        "slight_deg": 14.0,      # below this -> "slightly left/right", above -> "left/right"
    },
    # Proximity tiers from bbox geometry. DEFAULTS ONLY - calibrate on your glasses (docs/README).
    "proximity": {
        "imm_area": 0.30, "imm_bottom": 0.985, "imm_bottom_area": 0.12, "imm_bottom_height": 0.50,
        "near_area": 0.10, "near_bottom": 0.90,
        "med_area": 0.03, "med_bottom": 0.72,
        # used only when a detection carries distance_m (depth model / ToF sensor)
        "imm_m": 1.0, "near_m": 2.0, "med_m": 4.0,
    },
    "alerts": {
        "min_conf": 0.40,
        "class_min_conf": {},            # e.g. {"stairs_down": 0.30, "person": 0.5}
        "confirm_frames": 2,             # must be seen this many frames in a row before speaking
        "speak_max_proximity": "medium", # farthest tier spoken for obstacles (critical hazards: any)
        "cooldown_s": 1.0,               # min gap between "getting closer" repeats
        "reminder_s": 3.5,               # repeat while an obstacle stays IMMEDIATE
        "moved_s": 2.5,                  # min gap for "moved to the other side"
        "forget_s": 1.5,                 # unseen this long -> must be re-confirmed
        "memory_s": 8.0,                 # remember what was already spoken this long
        "max_items": 2,                  # max objects in one spoken sentence group
        "path_clear_message": True,      # say "Path clear." after a close hazard disappears
        "clear_after_s": 1.5,
        "crowd_threshold": 5,            # people in view -> "Crowded area"
        "use_clock_face": False,         # "person at 1 o'clock" instead of "slightly to your right"
        "variety": False,                # randomised synonyms (hurts phrase-cache hit rate)
    },
    "audio": {
        "sink": "aplay",                 # aplay | sounddevice | wav | dryrun | none
        "device": "plughw:1,0",          # PDF trap #5: always plughw (16k/22k resampling), not hw
        "buffer_ms": 80,
        "wav_path": "demo_output.wav",
    },
    "tts": {
        "engine": "piper",               # piper | sherpa | espeak | dryrun
        "voice_model": "voices/en_US-lessac-medium.onnx",
        "voice_config": None,            # default: <voice_model>.json
        "speed": 1.0,                    # 1.0 normal, 1.15 brisk (length_scale = 1/speed)
        "noise_scale": 0.667,
        "noise_w": 0.8,
        "speaker_id": None,
        "volume": 1.0,
        "num_threads": 2,
        "cache_dir": "cache",            # pre-rendered phrases (python -m smartsight_voice prebuild)
        "ram_cache_mb": 16,
        "write_cache": False,            # runtime writes to disk? keep False on the SD card
        "espeak_voice": "en-us",
        "espeak_speed_wpm": 165,
    },
    "llm": {
        "backend": "llama_cpp",          # llama_cpp | server | none
        "model_path": "models/SmolLM2-360M-Instruct-Q4_K_M.gguf",
        "n_ctx": 768,
        "n_threads": 2,                  # leave cores for YOLO / camera
        "max_tokens": 60,
        "temperature": 0.2,
        "timeout_s": 4.0,
        "idle_unload_s": 60,             # free the model's page-cache after idle (PDF trick #3)
        "server_url": "http://127.0.0.1:8080",   # llama-server / Ollama OpenAI-compatible endpoint
        "server_model": "smollm2-360m",
        "rewrite_describe": True,        # let the LLM make "what's around me" sound natural
    },
    "log": {"path": "/dev/shm/smartsight_events.jsonl", "max_bytes": 2000000},
    "system": {
        "startup_message": "SmartSight ready.",
        "battery_thresholds": [20, 10, 5],
        "thermal_warn_c": 75.0,
    },
}


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    base_dir = os.getcwd()
    if path:
        import yaml  # PyYAML
        with open(path, "r", encoding="utf-8") as f:
            deep_update(cfg, yaml.safe_load(f) or {})
        base_dir = os.path.dirname(os.path.abspath(path))
    if overrides:
        deep_update(cfg, overrides)
    cfg["_base_dir"] = base_dir
    return cfg


def resolve_path(cfg: Dict[str, Any], p: Optional[str]) -> Optional[str]:
    if not p:
        return p
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(cfg.get("_base_dir", os.getcwd()), p)
