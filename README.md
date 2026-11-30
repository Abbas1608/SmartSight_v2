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

## 🛠️ Environment Setup & Installation

All submodules (`smart_glasses` and `smartsight_voice_pkg`) run under a single unified Python 3.12 virtual environment named **`ss_v2.env`**.

### 1. Create & Activate `ss_v2.env`
From the project root directory (`SmartSight_v2`):

```powershell
# Create the virtual environment using Python 3.12
py -3.12 -m venv ss_v2.env

# Activate the virtual environment (PowerShell)
.\ss_v2.env\Scripts\Activate.ps1
# Or in Command Prompt:
# ss_v2.env\Scripts\activate.bat
```

### 2. Install Project Dependencies
Install the consolidated requirements:

```powershell
pip install -r requirements-ss_v2.txt
```

### 3. Install PyTorch with CUDA 12.1 Acceleration
To ensure GPU acceleration (NVIDIA RTX / CUDA 12.1) and avoid PyPI CPU-only overrides, install the CUDA 12.1 wheels with `--no-deps`:

```powershell
# Install PyTorch 2.5.1 with CUDA 12.1
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --no-deps --force-reinstall

# Pin sympy for torch 2.5.1 compatibility
pip install sympy==1.13.1 --no-deps
```

> **Note for CPU-only systems**: If your machine does not have an NVIDIA GPU, install the standard CPU build instead:
> `pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1`

### 4. Verify Environment Installation
Confirm GPU acceleration and dependencies are properly configured:

```powershell
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 🚀 Running the Project

Ensure `ss_v2.env` is activated before running any scripts.

### 1. Vision & Detection Pipeline
Navigate to `smart_glasses/` to run live webcam detection with voice alerts or explore training notebooks:
```powershell
cd smart_glasses
python detect_webcam_tts.py
```

### 2. Multilingual Voice Assistant
Navigate to `smartsight_voice_pkg/` to run the offline speech engine and assistant coordinator:
```powershell
cd smartsight_voice_pkg
python main.py
```

### 3. Interactive Web Dashboard
Run the Streamlit dashboard for simulated detection playback and audio testing:
```powershell
cd smartsight_voice_pkg
streamlit run dashboard/app.py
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
