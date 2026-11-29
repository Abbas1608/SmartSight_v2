# Smart Sight – Multilingual AI Voice Assistant (v2.0)
### Offline-First | Zero Paid APIs | Ultra-Low-Latency Edge Architecture

Smart Sight is an intelligent, multilingual assistive voice assistant designed for blind and visually impaired individuals wearing camera-equipped smart glasses. It consumes postprocessed detection results from an independently trained 17-class YOLOv8n object detector and translates them into immediate, natural spoken audio in **English, Hindi, and Marathi**.

---

## 1. Authoritative 17-Class Reference

Directly synchronized with the trained YOLOv8n model export (`SmartGlasses_Radxa_Package.zip` / `config/labels.txt`, `config/model_config.json`):

| # | Class Identifier | Spoken English | Hindi (हिंदी) | Marathi (मराठी) | Severity | Default Status |
|---|---|---|---|---|---|---|
| 1 | `animal` | animal | जानवर | प्राणी | P1 (Obstacle) | Ignored |
| 2 | `bus` | bus | बस | बस | **P0 (Danger)** | Active |
| 3 | `car` | car | कार | गाडी | **P0 (Danger)** | Active |
| 4 | `chair` | chair | कुर्सी | खुर्ची | P1 (Obstacle) | Active |
| 5 | `downstairs` | stairs going down | नीचे उतरने वाली सीढ़ियाँ | खाली उतरणाऱ्या पायऱ्या | **P0 (Danger)** | Active |
| 6 | `dustbin` | dustbin | कूड़ेदान | कचरापेटी | P1 (Obstacle) | Active |
| 7 | `footpath` | footpath | फुटपाथ | पदपथ | P2 (Info) | Active |
| 8 | `person` | person | व्यक्ति | व्यक्ती | P1 (Pedestrian) | Active |
| 9 | `pothole` | pothole | गड्ढा | खड्डा | **P0 (Danger)** | Active |
| 10 | `road_divider` | road divider | सड़क विभाजक | रस्ता दुभाजक | P1 (Obstacle) | Active |
| 11 | `streetlight` | streetlight | स्ट्रीट लाइट | पथदिवा | P1 (Obstacle) | Ignored |
| 12 | `table` | table | मेज | टेबल | P1 (Obstacle) | Active |
| 13 | `truck` | truck | ट्रक | ट्रक | **P0 (Danger)** | Active |
| 14 | `two_wheeler` | two-wheeler | दोपहिया वाहन | दुचाकी | **P0 (Danger)** | Ignored |
| 15 | `upstairs` | stairs going up | ऊपर जाने वाली सीढ़ियाँ | वर जाणाऱ्या पायऱ्या | **P0 (Danger)** | Active |
| 16 | `wall` | wall | दीवार | भिंत | P1 (Obstacle) | Active |
| 17 | `zebracrossing` | zebra crossing | ज़ेब्रा क्रॉसिंग | झेब्रा क्रॉसिंग | P2 (Info) | Active |

- **Danger Classes (P0 Priority - Immediate Preemption)**: `downstairs`, `upstairs`, `pothole`, `car`, `truck`, `bus`.
- **Ignored Classes by default (Low training sample volume)**: `streetlight`, `two_wheeler`, `animal`.

---

## 2. Key Architecture & Features

```
                      SMART SIGHT
                           │
                 DETECTION INPUT ADAPTER
                 (Single/Batch/JSON/UDP)
                           │
                  SPATIAL ZONE ANALYZER
                  (Left, Center, Right)
                           │
                       SCENE MEMORY
                 (4-sec Freshness Buffer)
                           │
                     DELTA FILTER
                 (Deduplication & Cooldown)
                           │
          ┌────────────────┴────────────────┐
          ▼                                 ▼
   AUTO HAZARD ALERTS              VOICE QUERIES
   (Deterministic Phrasebook)      (Intent Router)
          │                                 │
          └────────────────┬────────────────┘
                           ▼
                  MULTILINGUAL PHRASES
                  (English / Hindi / Marathi)
                           │
                 AUDIO PRIORITY ARBITER
                 (P0 Danger > P1 > P2 Dexter)
                           │
               PRE-RENDERED AUDIO CACHE
               (< 10 ms playback latency)
                           │
                    EARPHONE OUTPUT
```

- **Dual-Path Latency Separation**: Automatic safety alerts (< 5 ms) never wait on LLM generation, cloud network calls, or speech recognition.
- **Preemptive Audio Arbiter**: A P0 critical danger alert (stairs down, pothole, vehicle) cuts off current lower-priority playback in 10–30 ms.
- **100% Offline-First**: Uses local Windows SAPI / Piper TTS, local Faster-Whisper ASR, and in-memory pre-generated WAV audio cache.
- **Zero Paid APIs**: Absolutely no OpenAI, ElevenLabs, Google Cloud, or Azure billing dependencies.

---

## 3. Quick Start & Execution Commands (Windows)

### Prerequisites
Ensure Python 3.10+ is installed on Windows.

```powershell
cd C:\Users\Samar Manoj. Shahane\Desktop\smartsight_voice_pkg
pip install -r requirements.txt
```

### 1. Run Predefined Simulation Demos
Test automatic detection announcements with simulated scenarios:
```powershell
python main.py demo --scenario stairs_approach --fast
python main.py demo --scenario traffic_crossing --fast
python main.py demo --scenario indoor_obstacles --fast
```

### 2. Launch Streamlit Development Dashboard
Interactive UI with class dropdowns, confidence sliders, live scene view, and conversational query console:
```powershell
python main.py dashboard
# Opens automatically at http://localhost:8501
```

### 3. Interactive Terminal REPL
Talk to the assistant in English, Hindi, or Marathi, inject simulated objects live:
```powershell
python main.py repl
```
Example session:
```text
[SmartSight EN:AUTO] > What is in front of me?
-> Dexter [en]: I don't have current detection information. (Latency: 0.05 ms)

[SmartSight EN:AUTO] > detect downstairs
-> Injected simulated 'downstairs'. Alerts queued: 1

[SmartSight EN:AUTO] > What is in front of me?
-> Dexter [en]: Stairs going down detected ahead. (Latency: 0.04 ms)

[SmartSight EN:AUTO] > मेरे सामने क्या है?
-> Dexter [hi]: आपके सामने नीचे उतरने वाली सीढ़ियाँ है। (Latency: 0.04 ms)

[SmartSight EN:AUTO] > माझ्या समोर काय आहे?
-> Dexter [mr]: तुमच्या समोर खाली उतरणाऱ्या पायऱ्या आहे. (Latency: 0.04 ms)

[SmartSight EN:AUTO] > Switch to Hindi
-> Dexter [hi]: भाषा बदलकर हिंदी कर दी गई है। (Latency: 0.03 ms)
```

### 4. Run Automated Test Suite
Executes 20 unit and integration tests:
```powershell
python -m pytest tests/test_classes.py tests/test_detection.py tests/test_scene_memory.py tests/test_intents.py tests/test_language.py tests/test_audio_priority.py tests/test_integration.py -v
```

### 5. Run Performance & Latency Benchmark
```powershell
python main.py benchmark
```

---

## 4. Benchmark Performance Metrics

Measured on development machine:

| Operation | Engineering Target | Actual P50 | Actual P95 | Actual Max | Status |
|---|---|---|---|---|---|
| Detection Spatial Processing | $\le 10.0\text{ ms}$ | **0.0027 ms** | **0.0029 ms** | 0.1219 ms | **PASS** |
| Multilingual Phrase Formulation | $\le 5.0\text{ ms}$ | **0.0006 ms** | **0.0007 ms** | 0.0148 ms | **PASS** |
| Audio Cache Retrieval | $\le 10.0\text{ ms}$ | **0.0026 ms** | **0.0111 ms** | 0.0852 ms | **PASS** |
| Multilingual Intent Routing | $\le 5.0\text{ ms}$ | **0.0146 ms** | **0.0378 ms** | 0.4913 ms | **PASS** |
| End-to-End Pipeline to Audio Queue | $\le 20.0\text{ ms}$ | **0.0268 ms** | **0.0513 ms** | 0.2624 ms | **PASS** |

---

## 5. Free Technology & Licensing Documentation

| Technology | Purpose | Code License | Weights License | Offline? | Recurring Cost |
|---|---|---|---|---|---|
| **Python Standard Library** | Threading, Queues, Sockets | PSF License | N/A | Yes | $0 |
| **System.Speech / SAPI** | Local Windows Speech Synthesis | Microsoft Windows Built-in | Included with OS | Yes | $0 |
| **SoundDevice (PortAudio)** | Cross-platform real-time audio playback | MIT License | N/A | Yes | $0 |
| **Faster-Whisper (CTranslate2)** | Local Multilingual ASR (EN/HI/MR) | MIT License | MIT (OpenAI Whisper) | Yes (CPU INT8) | $0 |
| **Streamlit** | Testing Dashboard Interface | Apache 2.0 | N/A | Yes | $0 |
| **PyYAML & NumPy** | Configuration & Matrix math | MIT / BSD | N/A | Yes | $0 |
| **Piper TTS (VITS)** | Optional Neural Offline Speech | MIT License | Public Domain / CC0 | Yes | $0 |
