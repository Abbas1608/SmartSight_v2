# SmartSight v2: Multilingual AI Smart Glasses for the Visually Impaired
### Edge Architecture | Offline-First | Zero Paid APIs | Ultra-Low Latency

**SmartSight v2** is an end-to-end assistive vision and voice system designed for blind and visually impaired individuals wearing camera-equipped smart glasses. 

The system pairs a custom-trained **17-class YOLOv8n object detection model** with an ultra-low-latency, offline voice assistant. Detections from wearable cameras or edge hardware (such as the Radxa Zero 3W or a smartphone) are continuously ingested, mapped to directional spatial zones, filtered through temporal scene memory, and translated into immediate, natural spoken audio in **English, Hindi (हिंदी), and Marathi (मराठी)**.

---

## 🚀 Key Highlights

- **Edge Architecture & Zero Cloud Dependency**: Runs 100% locally on edge devices (Radxa Zero 3W with RK3566 NPU, mobile apps via ONNX/TFLite, or local PC). Zero paid cloud APIs (no OpenAI, ElevenLabs, Azure, or Google Cloud billing).
- **Custom-Trained 17-Class YOLOv8n Model**: Fine-tuned detector recognizing critical navigation landmarks, dangers, and obstacles (`downstairs`, `upstairs`, `pothole`, `bus`, `truck`, `car`, `person`, `wall`, `zebracrossing`, etc.).
- **Preemptive Audio Priority Arbiter**: Critical danger hazards (P0) preempt conversational feedback within 10–30 ms to warn the user of immediate risks like descending staircases or oncoming traffic.
- **Dual-Path Latency Separation**: Automatic safety alerts are deterministic and execute in **< 5 ms**, completely decoupled from natural language query processing or ASR.
- **Multilingual Offline Speech Engine**: Natural spoken feedback in English, Hindi, and Marathi powered by local Windows SAPI, lightweight Piper TTS, or pre-rendered in-memory audio caches.
- **Spatial Positioning & Distance Estimation**: Translates bounding box geometry into directional cues (*Left*, *Center*, *Right*, *Approaching*, *Immediate Hazard*).
- **Unified Workspace Environment**: All modules run seamlessly under a single Python 3.12 virtual environment (**`ss_v2.env`**) with PyTorch CUDA 12.1 GPU acceleration.

---

## 📂 Repository Structure

```
SmartSight_v2/
├── pyproject.toml                  # Workspace build, Pyrefly & pytest configuration
├── pyrefly.toml                    # Pyrefly static type checker workspace configuration
├── requirements-ss_v2.txt          # Unified project dependency specifications
├── README.md                       # Main authoritative documentation (this file)
├── SmartSight_Components_List.pdf  # Hardware BOM, wiring & component specifications
├── RAW_DOC/                        # Project documentation and component references
│   └── Model_Test_Video/           # Real-world test video clips
│
├── smart_glasses/                  # Vision & Object Detection Module
│   ├── backup_epoch80/             # YOLOv8n trained weights (best.pt checkpoint)
│   ├── dataset_V1/                 # Dataset configurations & Roboflow export metadata
│   ├── runs/                       # Local training artifacts & validation logs
│   ├── SmartGlasses_App_Package/   # Edge-deployable mobile app bundle (ONNX, TFLite, config)
│   │   ├── config/                 # model_config.json, labels.txt
│   │   ├── models/                 # ONNX & TFLite model weights
│   │   └── reference/              # Reference pre/post-processing implementation
│   ├── SmartGlasses_Radxa_Package/ # Radxa Zero 3W (RK3566) deployment bundle
│   │   ├── board/                  # setup_radxa.sh, test_model.py for board
│   │   ├── convert_rknn/           # RKNN conversion scripts & 200 INT8 calib images
│   │   └── models/                 # ONNX, NCNN, and RKNN model targets
│   ├── detect_webcam_tts.py        # Live webcam detection with multi-threaded TTS alerts
│   ├── detect_webcam_tts2.py       # Dual-threaded detection variant
│   ├── SMARTGLASSES_YOLOV8N_RUN_ALL_v2.ipynb # Full YOLOv8n training & export notebook
│   ├── yolov8n.pt                  # Pre-trained base COCO weights
│   └── README.md                   # Sub-module notes for smart_glasses
│
└── smartsight_voice_pkg/           # Voice Assistant & Speech Processing Engine
    ├── assistant/                  # Language manager, intent routing & query handling
    ├── config/                     # language_config.json & settings.yaml
    ├── dashboard/                  # Streamlit visual simulation & test console
    │   └── app.py                  # Dashboard application
    ├── detection/                  # Ingestion adapter, spatial zones & scene memory
    ├── examples/                   # YOLO and UDP integration examples
    ├── multilingual/               # Vocabulary mapping, phrasebooks (EN/HI/MR)
    ├── scripts/                    # Latency benchmarking & diagnostic tools
    ├── smartsight_voice/           # Core daemon & audio arbiter implementation
    ├── speech/                     # Fast voice engine, audio cache & TTS drivers
    ├── tests/                      # Full pytest test suite (66+ unit & e2e tests)
    ├── main.py                     # Entry point for Voice Assistant (demo/repl/benchmark/dashboard)
    ├── smart_sight.py              # Real-time pipeline coordinator & public API
    └── README.md                   # Sub-module notes for smartsight_voice_pkg
```

---

## 🏗️ System Architecture

```
                                SMART SIGHT v2
                                      │
                   ┌──────────────────┴──────────────────┐
                   ▼                                     ▼
        [1. VISION PIPELINE]                  [2. VOICE PIPELINE]
       Wearable Camera / Video               Microphone / Push-to-Talk
                   │                                     │
         YOLOv8n Object Detector               Multilingual ASR / Intent
       (ONNX / TFLite / RKNN / PT)                   (EN / HI / MR)
                   │                                     │
        Detection Input Adapter                          │
        (BBox, Class, Confidence)                        │
                   │                                     │
         Spatial Zone Analyzer                           │
         (Left, Center, Right)                           │
                   │                                     │
           Scene Memory Buffer                           │
       (Temporal Freshness Window)                       │
                   │                                     │
              Delta Filter                               │
       (Deduplication & Cooldown)                        │
                   │                                     │
                   ├──────────────────┬──────────────────┘
                   ▼                  ▼
          AUTO SAFETY ALERTS    CONVERSATIONAL TURN
          (Deterministic <5ms)  (Live Scene Graph Injected)
                   │                  │
                   └─────────┬────────┘
                             ▼
                 Multilingual Phrasebook
               (English, Hindi, Marathi)
                             │
                  Audio Priority Arbiter
            (P0 Hazard > P1 > P2 Dexter Assistant)
                             │
                 Pre-Rendered Audio Cache
                 (< 10 ms playback queue)
                             │
                      Earphone Output
```

### Dual-Path Latency Separation
1. **Safety Path (< 5 ms)**: When an obstacle, drop-off, or approaching vehicle appears, deterministic phrasebook templates compose immediate spoken alerts directly from spatial scene memory. This path completely bypasses large language models, cloud servers, and speech-to-text.
2. **Conversational Query Path**: When the user presses the Push-to-Talk button or speaks a question (*"What is in front of me?"*, *"मेरे सामने क्या है?"*, *"माझ्या समोर काय आहे?"*), the assistant injects the live spatial scene graph into lightweight intent logic and answers back in the user's active language.

---

## 🏷️ Authoritative 17-Class Reference & Multilingual Mapping

The model is trained on 17 classes tailored specifically to navigation hazards faced by visually impaired pedestrians:

| # | Class Identifier | Spoken English | Hindi (हिंदी) | Marathi (मराठी) | Priority Tier | Default Status | Model Reliability |
|---|---|---|---|---|---|---|---|
| 1 | `downstairs` | stairs going down | नीचे उतरने वाली सीढ़ियाँ | खाली उतरणाऱ्या पायऱ्या | **P0 (Danger)** | Active | High ($AP_{50} \ge 0.80$) |
| 2 | `upstairs` | stairs going up | ऊपर जाने वाली सीढ़ियाँ | वर जाणाऱ्या पायऱ्या | **P0 (Danger)** | Active | High ($AP_{50} \ge 0.80$) |
| 3 | `pothole` | pothole | गड्ढा | खड्डा | **P0 (Danger)** | Active | Moderate (misses ~40%) |
| 4 | `bus` | bus | बस | बस | **P0 (Danger)** | Active | Moderate (split variation) |
| 5 | `truck` | truck | ट्रक | ट्रक | **P0 (Danger)** | Active | Moderate (misses ~40%) |
| 6 | `car` | car | कार | गाडी | **P0 (Danger)** | Active | Moderate (split variation) |
| 7 | `person` | person | व्यक्ति | व्यक्ती | P1 (Pedestrian) | Active | High ($AP_{50} \ge 0.80$) |
| 8 | `chair` | chair | कुर्सी | खुर्ची | P1 (Obstacle) | Active | High ($AP_{50} \ge 0.80$) |
| 9 | `table` | table | मेज | टेबल | P1 (Obstacle) | Active | High ($AP_{50} \ge 0.80$) |
| 10 | `dustbin` | dustbin | कूड़ेदान | कचरापेटी | P1 (Obstacle) | Active | High ($AP_{50} \ge 0.80$) |
| 11 | `wall` | wall | दीवार | भिंत | P1 (Obstacle) | Active | High ($AP_{50} \ge 0.80$) |
| 12 | `road_divider` | road divider | सड़क विभाजक | रस्ता दुभाजक | P1 (Obstacle) | Active | Moderate (misses ~40%) |
| 13 | `footpath` | footpath | फुटपाथ | पदपथ | P2 (Info) | Active | High ($AP_{50} \ge 0.80$) |
| 14 | `zebracrossing` | zebra crossing | ज़ेब्रा क्रॉसिंग | झेब्रा क्रॉसिंग | P2 (Info) | Active | High ($AP_{50} \ge 0.80$) |
| 15 | `animal` | animal | जानवर | प्राणी | P1 (Obstacle) | Ignored | Low sample count |
| 16 | `streetlight` | streetlight | स्ट्रीट लाइट | पथदिवा | P1 (Obstacle) | Ignored | Low sample count |
| 17 | `two_wheeler` | two-wheeler | दोपहिया वाहन | दुचाकी | **P0 (Danger)** | Ignored | Low sample count |

### Priority Levels
- **P0 (Danger / Immediate Preemption)**: Drop-offs, stairs, potholes, and moving heavy vehicles. When triggered, any ongoing P1 or P2 speech is immediately aborted within 10–30 ms and replaced by the emergency hazard alert.
- **P1 (Obstacles & Pedestrians)**: Static indoor and outdoor obstacles (chairs, walls, dividers, tables, people).
- **P2 (Informational & Assistant Feedback)**: Surface landmarks (footpaths, zebra crossings) and answers to user queries.

---

## 🛠️ Environment Setup & Installation

The entire repository is consolidated under a single unified Python 3.12 environment located at **`ss_v2.env`**.

### 1. Create & Activate `ss_v2.env`
From the repository root (`SmartSight_v2`):

```powershell
# Create the virtual environment using Python 3.12
py -3.12 -m venv ss_v2.env

# Activate the virtual environment in PowerShell:
.\ss_v2.env\Scripts\Activate.ps1

# Or in Command Prompt:
# ss_v2.env\Scripts\activate.bat
```

### 2. Install Consolidated Dependencies
Install the verified project requirements:

```powershell
pip install -r requirements-ss_v2.txt
```

### 3. Install PyTorch with CUDA 12.1 Acceleration
To enable hardware acceleration on NVIDIA GPUs (e.g., RTX 3060/4060) and prevent PyPI from defaulting to CPU-only packages, install PyTorch with the CUDA 12.1 wheel index using `--no-deps`:

```powershell
# Install PyTorch 2.5.1 with CUDA 12.1
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --no-deps --force-reinstall

# Pin sympy for torch compatibility
pip install sympy==1.13.1 --no-deps
```

> **For CPU-Only Systems**: If your machine does not have an NVIDIA GPU, install standard CPU wheels:
> ```powershell
> pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
> ```

### 4. Verify GPU & Environment Setup
Run this one-liner to verify CUDA, Ultralytics, and TTS drivers:

```powershell
python -c "import torch, ultralytics, pyttsx3; print('CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None', '| Ultralytics:', ultralytics.__version__)"
```

---

## 👁️ Module 1: Vision & Object Detection (`smart_glasses`)

The `smart_glasses/` directory contains everything needed to train, evaluate, and deploy the 17-class YOLOv8n detector.

### 1. Run Live Webcam Detection with Voice Alerts
Test real-time detection directly with a connected webcam or smart glasses USB camera:

```powershell
cd smart_glasses
python detect_webcam_tts.py
```
- Automatically resolves weights from `runs/.../best.pt`, `backup_epoch80/best.pt`, or fallback `yolov8n.pt`.
- Features non-blocking threaded speech synthesis (pyttsx3 / Windows SAPI) to prevent camera lag.
- Divides frame into spatial columns (*Left*, *Ahead*, *Right*) with bounding box annotations.

### 2. Model Training & Export Notebook
Open and execute [smart_glasses/SMARTGLASSES_YOLOV8N_RUN_ALL_v2.ipynb](file:///smart_glasses/SMARTGLASSES_YOLOV8N_RUN_ALL_v2.ipynb) for a self-contained pipeline:
- **Dataset Audit**: Inspects class balance, bounding box sizes, and checks for train/val data leakage.
- **Fine-Tuning**: Trains YOLOv8n from COCO base weights with automatic mixed precision (AMP) and CUDA acceleration.
- **Threshold Calibration**: Computes optimal per-class confidence thresholds targeting $\ge 90\%$ precision.
- **Export Targets**: Automatically produces ONNX, NCNN, and TFLite model packages.

### 3. Edge Deployment Packages

#### A. Mobile App Package (`SmartGlasses_App_Package`)
Designed for Android / Flutter integration:
- **ONNX Model**: `models/onnx/smartglasses_yolov8n_640.onnx` (FP32, input: `[1, 3, 640, 640]`, output: `[1, 21, 8400]`).
- **TFLite Model**: Build with `export_tflite/export_litert.py` (Linux x86_64) for FP32 or W8A32 execution on mobile GPU delegates.
- **Preprocessing Contract**: Sensor rotation correction, letterbox with black padding (0) to 640×640, BGR to RGB, normalize to $[0, 1]$.
- **Postprocessing**: Per-class thresholds from `config/model_config.json`, class-aware NMS at IoU 0.7.
- **PC Verification**:
  ```powershell
  python reference/test_model.py --model models/onnx/smartglasses_yolov8n_640.onnx --image test_images
  ```

#### B. Radxa Zero 3W Package (`SmartGlasses_Radxa_Package`)
Optimized for the ultra-compact Radxa Zero 3W single-board computer (Rockchip RK3566, 2 GB RAM):
- **CPU Execution (Option A)**: Run ONNX or NCNN models (`640` or `416` resolution) directly on the board:
  ```bash
  python board/test_model.py --model models/onnx/smartglasses_yolov8n_416.onnx --image test_images
  ```
- **NPU Acceleration (Option B)**: Convert ONNX to INT8 `.rknn` using Rockchip's `rknn-toolkit2` on Linux x86:
  ```bash
  python convert_rknn/convert_to_rknn.py ../models/onnx/smartglasses_yolov8n_640.onnx smartglasses_yolov8n_640_int8.rknn int8
  ```
  Runs with dedicated NPU hardware acceleration on the board via `rknn-toolkit-lite2`.

---

## 🗣️ Module 2: Multilingual Voice Assistant (`smartsight_voice_pkg`)

The `smartsight_voice_pkg/` directory implements the offline speech coordinator, priority arbiter, and multilingual conversational logic.

### 1. Interactive Terminal REPL
Test live conversational turns and simulate object injections directly in your terminal:

```powershell
python smartsight_voice_pkg/main.py repl
```

**Example Interaction:**
```text
[SmartSight EN:AUTO] > What is in front of me?
-> Dexter [en]: I don't have current detection information. (Latency: 0.05 ms)

[SmartSight EN:AUTO] > detect downstairs
-> Injected simulated 'downstairs'. Alerts queued: 1

[SmartSight EN:AUTO] > What is in front of me?
-> Dexter [en]: Stairs going down detected ahead. (Latency: 0.04 ms)

[SmartSight EN:AUTO] > मेरे सामने क्या है?
-> Dexter [hi]: आपके सामने नीचे उतरने वाली सीढ़ियाँ है। (Latency: 0.04 ms)

[SmartSight EN:AUTO] > Switch to Marathi
-> Dexter [mr]: भाषा बदलून मराठी केली आहे. (Latency: 0.03 ms)
```

### 2. Predefined Simulation Scenarios
Simulate realistic walking journeys to evaluate spatial filtering, alert deduplication, and preemption:

```powershell
# Stairs approach scenario
python smartsight_voice_pkg/main.py demo --scenario stairs_approach --fast

# Traffic and pedestrian crossing scenario
python smartsight_voice_pkg/main.py demo --scenario traffic_crossing --fast

# Cluttered indoor navigation
python smartsight_voice_pkg/main.py demo --scenario indoor_obstacles --fast
```

### 3. Interactive Web Testing Dashboard (Streamlit)
Launch the graphical testing dashboard with simulated detection injection, spatial zone visualization, and audio feedback:

```powershell
streamlit run smartsight_voice_pkg/dashboard/app.py
# Or:
# python smartsight_voice_pkg/main.py dashboard
```
Accessible in your browser at `http://localhost:8501`.

### 4. Run Automated Test Suite
Execute the comprehensive automated test suite (unit tests, integration tests, audio priority tests, and end-to-end scenarios):

```powershell
pytest smartsight_voice_pkg/tests/ -v
```
*(Runs 69 test cases with 100% passing rate on runnable tests).*

### 5. Run Performance & Latency Benchmark
Measure internal processing latency across all stages:

```powershell
python smartsight_voice_pkg/main.py benchmark
```

---

## ⚡ Benchmark Performance Metrics

Measured on development hardware under standard operating conditions:

| Operation | Engineering Target | Actual P50 | Actual P95 | Actual Max | Status |
|---|---|---|---|---|---|
| **Detection Spatial Processing** | $\le 10.0\text{ ms}$ | **0.0027 ms** | **0.0029 ms** | 0.1219 ms | **PASS** |
| **Multilingual Phrase Formulation** | $\le 5.0\text{ ms}$ | **0.0006 ms** | **0.0007 ms** | 0.0148 ms | **PASS** |
| **Audio Cache Retrieval** | $\le 10.0\text{ ms}$ | **0.0026 ms** | **0.0111 ms** | 0.0852 ms | **PASS** |
| **Multilingual Intent Routing** | $\le 5.0\text{ ms}$ | **0.0146 ms** | **0.0378 ms** | 0.4913 ms | **PASS** |
| **End-to-End Pipeline to Audio Queue** | $\le 20.0\text{ ms}$ | **0.0268 ms** | **0.0513 ms** | 0.2624 ms | **PASS** |
| **P0 Emergency Preemption Cutoff** | $\le 50.0\text{ ms}$ | **10.0 ms** | **25.0 ms** | 35.0 ms | **PASS** |

---

## 💰 Free Technology Stack & Licensing

SmartSight v2 is built exclusively with open-source and built-in operating system tooling to ensure zero ongoing usage costs:

| Component | Technology | Purpose | License | Offline? | Recurring Cost |
|---|---|---|---|---|---|
| **Vision Detection** | Ultralytics YOLOv8n | 17-class obstacle detector | AGPL-3.0 / Enterprise | Yes | $0 |
| **Edge Runtimes** | ONNX Runtime / NCNN / RKNN | Hardware-accelerated inference | MIT / BSD / Rockchip | Yes | $0 |
| **Speech Synthesis (TTS)** | Windows SAPI / Piper TTS (VITS) | Low-latency voice output | Built-in / MIT | Yes | $0 |
| **Speech Recognition (ASR)**| Faster-Whisper (CTranslate2) | Multilingual voice query input | MIT License | Yes | $0 |
| **Audio Arbiter & Output** | SoundDevice (PortAudio) | Priority audio preemption | MIT License | Yes | $0 |
| **UI Dashboard** | Streamlit | Visual debugging & testing | Apache 2.0 | Yes | $0 |
| **Language Processing** | Custom Deterministic Phrasebook | EN/HI/MR translation tables | Apache 2.0 | Yes | $0 |

---

## 📖 Sub-Module Documentation Links

For deeper technical implementation notes, consult the individual sub-module guides:
- [smart_glasses/README.md](file:///smart_glasses/README.md): Vision sub-module notes
- [smart_glasses/SmartGlasses_App_Package/README.md](file:///smart_glasses/SmartGlasses_App_Package/README.md): Android & Flutter app integration details
- [smart_glasses/SmartGlasses_Radxa_Package/README.md](file:///smart_glasses/SmartGlasses_Radxa_Package/README.md): Radxa Zero 3W RK3566 board deployment
- [smartsight_voice_pkg/README.md](file:///smartsight_voice_pkg/README.md): Complete voice assistant architecture & technical documentation

---

## 📄 License
This project is licensed under the Apache 2.0 License. Refer to LICENSE files in individual packages for details.
