# SmartSight v2: Multilingual AI Smart Glasses for the Visually Impaired

**SmartSight v2** is an end-to-end assistive vision system designed for blind and visually impaired individuals. Combining a custom-trained 17-class YOLOv8n object detection model with an offline, zero-paid-API multilingual voice assistant, SmartSight provides real-time spatial obstacle avoidance and environmental awareness in **English, Hindi, and Marathi**.

---

## 🚀 Key Highlights

- **Edge Architecture & Low Latency**: Runs locally on edge compute (e.g., Radxa Zero 3W, Raspberry Pi, or local PC) with zero cloud dependency.
- **Trained 17-Class Model**: Fine-tuned YOLOv8n detector recognizing critical navigation landmarks, dangers, and obstacles (`downstairs`, `upstairs`, `pothole`, `bus`, `truck`, `car`, `person`, `wall`, `zebracrossing`, etc.).
- **Prioritized Alerts**: Danger hazards (P0) immediately preempt conversational feedback to warn the user of immediate risks.
- **Multilingual TTS Engine**: Natural offline speech feedback supporting English, Hindi (हिंदी), and Marathi (मराठी).
- **Spatial Positioning**: Translates bounding box detections into directional cues (*Left*, *Center*, *Right*, *Approaching*).

---

## 📂 Repository Structure

```
SmartSight_v2/
├── RAW_DOC/                        # Project documentation and component references
│   └── Model_Test_Video/           # Test video references
├── smart_glasses/                  # Vision & Object Detection Module
│   ├── backup_epoch80/             # YOLOv8n model checkpoint weights
│   ├── dataset_V1/                 # Dataset configurations & Roboflow metadata
│   ├── SmartGlasses_App_Package/   # Edge-deployable detection app package
│   ├── SmartGlasses_Radxa_Package/ # Optimized Radxa/RKNN deployment bundle
│   ├── detect_webcam_tts.py        # Live webcam detection with voice pipeline
│   ├── SMARTGLASSES_YOLOV8N_RUN_ALL_v2.ipynb # Training & evaluation notebook
│   └── yolov8n.pt                  # Pre-trained base weights
├── smartsight_voice_pkg/           # Voice Assistant & Speech Processing Engine
│   ├── assistant/                  # Assistant logic and audio orchestration
│   ├── multilingual/               # Translation and language mapping
│   ├── speech/                     # Edge TTS synthesizer (e.g., WinRT/Piper/eSpeak)
│   ├── config.yaml                 # Voice and severity configuration
│   ├── main.py                     # Assistant entry point
│   └── smart_sight.py              # Real-time pipeline coordinator
├── SmartSight_Components_List.pdf  # Hardware & BOM specifications
├── .gitignore                      # Git ignore rules for datasets, venv, and archives
└── README.md                       # Project overview and documentation
```

---

## 🛠️ Getting Started

### 1. Vision & Detection Pipeline
Navigate to `smart_glasses/` to explore detection scripts or train/export the model:
```bash
cd smart_glasses
python detect_webcam_tts.py
```

### 2. Multilingual Voice Assistant
Navigate to `smartsight_voice_pkg/` to run the voice assistant module:
```bash
cd smartsight_voice_pkg
pip install -r requirements.txt
python main.py
```

---

## 🏷️ 17-Class Severity Reference

| Category | Classes |
|---|---|
| **P0 (Danger / Immediate Preemption)** | `downstairs`, `upstairs`, `pothole`, `bus`, `truck`, `car` |
| **P1 (Obstacle / Pedestrian)** | `chair`, `dustbin`, `person`, `table`, `wall`, `road_divider` |
| **P2 (Informational)** | `footpath`, `zebracrossing` |

---

## 📄 License
This project is licensed under the Apache 2.0 / MIT License - see repository details.
