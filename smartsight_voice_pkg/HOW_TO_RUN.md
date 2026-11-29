# 🦯 Smart Sight – How to Run

Complete step-by-step guide for running the Smart Sight Multilingual AI Voice Assistant on Windows.

---

## 📋 Prerequisites

| Requirement | Minimum version | Check command |
|-------------|-----------------|---------------|
| Python | 3.10+ | `python --version` |
| pip | any | `pip --version` |
| Internet | Required for voice input (Google ASR) | — |
| Microphone | Any built-in or USB mic | Windows Sound settings |
| Speakers / Earphones | Any | Windows Sound settings |

---

## 1. Install Dependencies

Open PowerShell inside the project folder and run:

```powershell
cd "C:\Users\Samar Manoj. Shahane\Desktop\smartsight_voice_pkg"
pip install -r requirements.txt
```

> [!NOTE]
> `SpeechRecognition` and `pyaudio` are now included in `requirements.txt` and will be installed automatically.

---

## 2. Verify Audio Is Working (Self-Test)

Run the audio self-test first. You should hear four spoken phrases:

```powershell
python main.py selftest
```

**Expected output:**
```
=================================================================
 SMART SIGHT - AUDIO & HARDWARE SELF-TEST
=================================================================
TTS Engine        : windows_speech
Pre-cached Assets : 195

1. Speaking in English: 'Smart Sight voice assistant is online and working.'
2. Speaking hazard alert: 'Stop! Stairs going down ahead.'
3. Speaking in Hindi: 'स्मार्ट साइट तैयार है।'
4. Speaking in Marathi: 'स्मार्ट साईट सज्ज आहे.'

[Test Complete] Total phrases spoken: 4
```

> [!IMPORTANT]
> If you only hear English but not Hindi/Marathi, you need to install Hindi and Marathi Windows voices:
> **Settings → Time & Language → Speech → Manage voices → Add "Hindi (India)" and "Marathi (India)"**
> Then re-run: `python scripts/generate_audio_cache.py`

---

## 3. Run a Demo Scenario (No Mic Needed)

Demos simulate object detection automatically — no camera, no real model needed.

```powershell
python main.py demo --scenario stairs_approach
```

**Available scenarios:**

| Scenario | What it simulates |
|----------|-------------------|
| `stairs_approach` | Descending stairs getting closer |
| `pothole_hazard` | Road pothole appearing ahead |
| `traffic_crossing` | Car + bus at a zebra crossing |
| `indoor_obstacles` | Chair, table, wall indoors |
| `sidewalk_stroll` | Footpath with a person and dustbin |
| `all_17_classes_sweep` | Cycles through all 17 detected classes |

**Run fast (no delays between frames):**
```powershell
python main.py demo --scenario traffic_crossing --fast
```

**Run without sound (text-only output):**
```powershell
python main.py demo --scenario indoor_obstacles --dryrun
```

---

## 4. 100% Hands-Free Voice Assistant (Wake-Word Mode) 🎙

This is the true assistive mode for visually impaired users: **Zero typing, zero key-pressing**. The assistant continuously listens for the wake phrase **"Hey Smart Sight"** (or in Marathi **"हे स्मार्ट साईट"** / Hindi **"हे स्मार्ट साइट"**).

```powershell
python main.py live --simulate stairs_approach
```

### How to use it:
1. Run the command above.
2. The assistant speaks: *"Smart Sight is ready. Say 'Hey Smart Sight' followed by your question."*
3. You speak naturally to your computer:
   * **"Hey Smart Sight, what is in front of me?"**
   * **"Hey Smart Sight, are there stairs ahead?"**
   * **"Hey Smart Sight, switch to Marathi"**
   * **"हे स्मार्ट साईट, समोर काय आहे?"**
4. If you just say **"Hey Smart Sight"**, Dexter replies: *"Yes, I am listening..."* and waits for your question!
5. To test different obstacle environments, change `--simulate`:
   ```powershell
   python main.py live --simulate traffic_crossing
   python main.py live --simulate indoor_obstacles
   python main.py live --simulate pothole_hazard
   ```
6. Press `Ctrl + C` in the terminal anytime to stop.

---

## 5. Use the Interactive REPL (Type or Push-Enter)

The REPL lets you type **or speak** queries to the assistant in real time.

```powershell
python main.py repl
```

### 4a. Voice Input (Speak your query)

> [!IMPORTANT]
> Voice input requires an internet connection (Google Speech API).

When the REPL starts you will see the **🎙** indicator:

```
[SmartSight EN:AUTO] 🎙 >
```

**To activate the microphone:**
1. Press **Enter** on an **empty line** (don't type anything, just press Enter)
2. Wait for: `🎙  Listening… (speak now, up to 10s)`
3. **Speak your query** clearly
4. Wait for: `✅  You said: "what is in front of me"`
5. The assistant replies in the current language

### 4b. Type your query

Just type normally and press Enter:

```
[SmartSight EN:AUTO] 🎙 > what is in front of me
-> Dexter [en]: I don't have any current surroundings information. (Latency: 0.12 ms)
```

### 4c. Special REPL Commands

| Command | What it does |
|---------|--------------|
| `detect <class>` | Inject a simulated object (e.g. `detect downstairs`) |
| `clear` | Clear all detected objects from memory |
| `status` | Print current assistant status and metrics |
| `switch to hindi` | Switch language to Hindi |
| `switch to marathi` | Switch language to Marathi |
| `switch to english` | Switch language back to English |
| `voice on` | Enable microphone input |
| `voice off` | Disable microphone input (text-only) |
| `exit` / `quit` | Quit the REPL |

### 4d. Example REPL Session

```
[SmartSight EN:AUTO] 🎙 > detect downstairs
-> Injected simulated 'downstairs'. Alerts queued: 1

[SmartSight EN:AUTO] 🎙 > what is in front of me
-> Dexter [en]: Stairs going down are directly ahead. (Latency: 0.45 ms)

[SmartSight EN:AUTO] 🎙 > switch to marathi
-> Dexter [mr]: भाषा बदलून मराठी करण्यात आली आहे. (Latency: 1.42 ms)

[SmartSight MR:LOCKED] 🎙 >        ← press Enter here to use mic
🎙  Listening… (speak now, up to 10s)
🔄  Transcribing…
✅  You said: "माझ्या समोर काय आहे"
-> Dexter [mr]: तुमच्या समोर पायऱ्या आहेत. (Latency: 0.51 ms)
```

**Text-only mode (no mic):**
```powershell
python main.py repl --novoice
```

---

## 5. Run the Dashboard (Visual Interface)

```powershell
python main.py dashboard
```

This launches a **Streamlit web app** in your browser at `http://localhost:8501`.

> [!NOTE]
> Requires `streamlit` — already in `requirements.txt`.

---

## 6. Run Performance Benchmarks

```powershell
python main.py benchmark
```

---

## 7. Regenerate Audio Cache

If you install new Windows voices or change audio settings, regenerate the cache:

```powershell
python scripts/generate_audio_cache.py
```

---

## 🗂️ Project Structure

```
smartsight_voice_pkg/
│
├── main.py                      ← Entry point — run all commands from here
├── smart_sight.py               ← Core assistant class
├── config.yaml                  ← Main configuration file
├── requirements.txt             ← All Python dependencies
│
├── assistant/                   ← Intent routing, language manager, query processor
├── detection/                   ← Object detection schema, adapter, scene memory
│   └── mock_provider.py         ← Simulated detection scenarios
├── multilingual/                ← Phrasebook (EN/HI/MR), response generator
├── speech/
│   ├── tts.py                   ← Text-to-Speech (Windows SAPI / DryRun)
│   ├── asr.py                   ← Speech recognition engine layer
│   ├── mic_input.py             ← 🆕 Microphone voice input (SpeechRecognition)
│   ├── audio_manager.py         ← Priority audio queue and playback
│   ├── audio_cache.py           ← Pre-rendered WAV cache (sub-ms playback)
│   └── vad.py                   ← Voice Activity Detection
├── assets/audio_cache/          ← Pre-rendered WAV files
├── scripts/
│   ├── generate_audio_cache.py  ← Rebuild audio cache
│   └── benchmark_speech.py      ← Latency benchmarks
├── tests/                       ← Pytest test suite
└── dashboard/app.py             ← Streamlit visual dashboard
```

---

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: speech_recognition` | Run `pip install SpeechRecognition pyaudio` |
| `ModuleNotFoundError: pyaudio` | Run `pip install pyaudio` |
| Press Enter but mic doesn't activate | Make sure you pressed Enter on a **completely empty** line |
| Voice input says "Google Speech API error" | Check your internet connection; or type your query instead |
| Hindi / Marathi not spoken (only English) | Install Hindi & Marathi Windows voices via Settings → Speech → Manage voices |
| `OSError: no default input device` | Enable your microphone in Windows Sound settings |
| Demo runs but no audio heard | Check speaker volume; run `python main.py selftest` first |
| `streamlit not found` | Run `pip install streamlit` |

---

## 🚀 Quick Start (TL;DR)

```powershell
# 1. Install everything
pip install -r requirements.txt

# 2. Test audio
python main.py selftest

# 3. 🎙 HANDS-FREE WAKE-WORD MODE (Say "Hey Smart Sight")
python main.py live --simulate stairs_approach

# 4. Or interactive REPL mode (type or press enter to speak)
python main.py repl --simulate stairs_approach
```

