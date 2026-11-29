# SmartSight Voice Assistant

Turns the ML model's detections into **natural spoken English in the earphones**, on the Radxa Zero 3W.

```
 YOLOv8n (NPU)  ──detections──►  [ spatial ]  where? how close?          ─┐
 + tracker                       [ delta filter ]  say only what changed   │  reflex path
                                 [ phrasebook ]  "Stop, table in front."   │  < 5 ms, 0 MB
                                                                           ▼
                                                              [ priority audio arbiter ]──► Piper TTS ──► USB DAC ──► earphones
                                                                           ▲   P0 drop/vehicle > P1 nav > P2 Dexter > P3 OCR
 spoken question ──STT──► [ Dexter ]── reflex intents (path clear? repeat? battery?)      pre-empts by killing playback
                              └─ open questions ─► small LLM (SmolLM2-360M / Qwen2.5-0.5B GGUF, CPU) + live scene graph
```

Designed against `SmarSight_V2.pdf`: NPU stays 100 % for YOLO (RKLLM does not support the RK3566), LLM runs on the A55 cores through llama.cpp/GGUF/mmap, one Python process, no SD-card writes at runtime, `plughw` audio, preemptive audio priorities.

## Key design decision: the LLM is NOT in the warning path
At 12–18 tokens/s a sentence takes 1–2 s. “Stop, table in front” must be instant, so hazard/obstacle alerts come from the **deterministic phrase engine** (`phrasebook.py`) and a **pre-rendered audio cache**. The small LLM is used for what it is good at: answering open spoken questions with the live scene graph, and turning “what is around me?” into one natural sentence. Every LLM answer is validated (length, no distances/“safe to walk”, must keep the facts) and falls back to the template text on any doubt or timeout.

## What you get

| File | Role |
|---|---|
| `smartsight_voice/app.py` | `VoiceAssistant` — the one object you wire in (`update()`, `ask()`, `interrupt()`, `notify_battery()`) |
| `spatial.py` | bbox → direction (in front / slightly left / on your right) and closeness tier |
| `delta_filter.py` | speaks only new / closer / moved / still-blocking; “path clear”; “crowded area” |
| `phrasebook.py` | NLP layer 1: adds the English words (“Stop,” “Careful,” “stairs going down in front”) |
| `vocab.py` | class → spoken name + severity. **Edit to match your model's labels** |
| `llm.py`, `assistant.py` | NLP layer 2: small LLM + Dexter intents |
| `tts.py` | Piper / sherpa / espeak engines, `aplay` sink, phrase cache |
| `arbiter.py` | preemptive priority audio queue |
| `scene.py` | what the assistant “records”: 10 s scene memory + capped JSONL event log (in RAM) |
| `sim.py`, `cli.py` | built-in simulated detections and commands |
| `config.yaml` | everything tunable, incl. **`tts.voice_model`** (your voice slot) |
| `docs/TTS_GUIDE.md` | voice setup guide · `docs/FEATURES.md` extra features |
| `tests/` | 49 tests (1 needs a voice file: `SMARTSIGHT_TEST_VOICE=...`) |

## Quick start (laptop, 2 minutes)
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q tests                                  # all green
python -m smartsight_voice --engine dryrun --llm none sim  # watch alerts for 4 simulated scenes (text only)
bash scripts/download_voice.sh                             # Piper voice (~63 MB)
python -m smartsight_voice --sink sounddevice --llm none sim --scenario stairs_down   # pip install sounddevice first
```
`demo_audio/` + `demo_all_alerts.wav` contain the real alert audio rendered with the lessac-medium Piper voice from the four simulated scenes, so you can hear the result right now.

## Deploy on the Radxa
```bash
bash scripts/install_radxa.sh        # venv, alsa-utils, piper-tts
aplay -l                             # find the DAC card -> config.yaml audio.device: "plughw:<card>,0"
bash scripts/download_voice.sh
python -m smartsight_voice selftest  # you should hear: "Stop, table in front."
python -m smartsight_voice prebuild  # one-off, pre-renders alerts (instant playback; ~10-15 min on the Radxa)
```
Optional LLM: `bash scripts/download_models.sh` then `pip install llama-cpp-python` (compiles, 10–20 min; or run llama.cpp's `llama-server` and set `llm.backend: server`). Set `n_threads: 2`.
Service: copy the folder to `/opt/smartsight-voice`, install `smartsight-voice.service` (or import `VoiceAssistant` in your single-process daemon — see `examples/yolo_integration.py`).

## Wiring it to your detector
```python
from smartsight_voice import VoiceAssistant
va = VoiceAssistant.from_config("config.yaml"); va.start()
va.update([{"class": "stairs_down", "conf": 0.8, "bbox": [x1, y1, x2, y2], "track_id": 3}], frame_size=(640, 640))
va.ask("is the path clear")      # text from your STT
va.interrupt()                   # PTT short press: silence Dexter, never silences a P0 warning
va.notify_battery(pct)           # MAX17048 -> "Battery low, 20 percent."
```
Or send JSON over UDP from another process (`examples/send_detections_udp.py`). Class names are normalised (`Dining Table`, `stairs-descending`, `manhole` all map to known classes); unknown classes are still spoken by their own name.

## What it says
| Detection | Spoken |
|---|---|
| table, in front, immediate | “Stop, table in front.” |
| stairs_down, in front, near | “Careful, stairs going down in front.” |
| stairs_down, in front, immediate | “Stop! Stairs going down in front.” |
| car approaching from the right | “Careful, car approaching from your right.” |
| 2 chairs on the left | “Two chairs on your left.” |
| 7 people | “Crowded area, 7 people around you.” |
| hazard gone | “Path clear.” |

## Calibrating closeness
Closeness tiers (very close / close / a few steps / far) come from bbox size and bottom edge — they are **defaults, not physics**. With the camera tilted 6–8° down at eye height, anything within ~3 m has its ground contact below the frame, so size takes over. Stand at 1 m, 2 m and 4 m from a box/chair, note the bbox, and edit `proximity:` in `config.yaml`. Better: feed `distance_m` from a ToF/depth source (docs/FEATURES.md #3, #4). The assistant never speaks metres, in line with trap #4 of your PDF.

## Verified vs not verified (honest status)
Tested here (x86 Linux sandbox, Python 3.13): detection → alert logic, arbiter pre-emption, phrase cache, `aplay` streaming/abort (with a stand-in `aplay`), espeak WAV parsing (stand-in binary), llama-server HTTP backend (stand-in server), UDP input, **real Piper synthesis with en_US-lessac-medium** (audio rendered to WAV, `piper-tts` 1.8.0, sherpa-onnx 1.13.8).
**Not yet run, you must check on the hardware:** real ALSA output through your USB-C DAC; Piper speed on the Cortex-A55 (hence the cache); `llama-cpp-python` with a real GGUF (my sandbox cannot reach Hugging Face to download one — the code path is written to the library's documented API and degrades to template-only if anything fails); `espeak-ng` with a real binary; GGUF/Piper download URLs in `scripts/` (if one 404s, take the file from the repo page).
Speech-to-text is not included — use sherpa-onnx Moonshine/SenseVoice from your PDF and call `va.ask(text)`.
