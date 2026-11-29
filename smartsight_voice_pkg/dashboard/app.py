"""Smart Sight - Standalone Development & Testing Dashboard.

Provides an interactive Streamlit UI for:
  - 17-class simulated detection injection
  - Predefined scenario walkthroughs
  - Real-time multilingual voice query testing (EN / HI / MR)
  - Audio prioritization & latency telemetry
"""
from __future__ import annotations

import json
import os
import sys
import time
import streamlit as st

# Ensure repository root is in python path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from multilingual.vocab import MODEL_CLASSES, CLASS_VOCABULARY, get_class_info
from detection.schema import BoundingBox, DetectionEvent, RawDetection
from detection.mock_provider import MockDetectionProvider, PREDEFINED_SCENARIOS
from speech.tts import DryRunTTS, WindowsSpeechTTS
from speech.audio_cache import AudioCache
from smart_sight import SmartSightVoiceAssistant

# Configure Streamlit page
st.set_page_config(
    page_title="Smart Sight Assistant Dashboard",
    page_icon="👓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize Assistant in session state
if "assistant" not in st.session_state:
    cache = AudioCache("assets/audio_cache")
    tts = WindowsSpeechTTS(cache=cache) if os.name == "nt" else DryRunTTS(cache=cache)
    st.session_state.assistant = SmartSightVoiceAssistant(tts=tts, cache=cache)
    st.session_state.assistant.start(greet=False)
    st.session_state.conversation_history = []
    st.session_state.event_log = []

va: SmartSightVoiceAssistant = st.session_state.assistant

# Header Banner
st.title("👓 Smart Sight: Multilingual AI Voice Assistant")
st.caption("Standalone Development, Simulated ML Integration & Technical Testing Interface")

st.info(
    "⚠️ **DEVELOPMENT SIMULATOR NOTICE:** All detections triggered here are simulated test data "
    "for evaluating the 17-class multilingual processing, delta filtering, and audio prioritization pipeline."
)

# Sidebar: Assistant Status & Language Controls
with st.sidebar:
    st.header("⚙️ Assistant Status")
    status = va.get_status()

    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.metric("Active Language", status["active_language"].upper())
    with col_l2:
        st.metric("Language Mode", status["language_mode"].upper())

    st.write("---")
    st.subheader("🌐 Language Switcher")
    sel_lang = st.selectbox(
        "Lock Language",
        options=["en", "hi", "mr"],
        format_func=lambda x: {"en": "English", "hi": "हिंदी (Hindi)", "mr": "मराठी (Marathi)"}[x],
        index=["en", "hi", "mr"].index(status["active_language"]),
    )
    if st.button("Set Locked Language"):
        conf = va.switch_language(sel_lang)
        st.success(conf)

    if st.button("Enable AUTO Language Mode"):
        conf = va.set_auto_language_mode()
        st.success(conf)

    st.write("---")
    st.subheader("🔊 Audio Cache Telemetry")
    st.metric("Cache Hit Rate", status["audio_cache_hit_rate"])
    st.metric("Total Announcements", status["spoken_count"])
    st.metric("Avg Latency (ms)", f"{status['avg_latency_ms']} ms")

    if st.button("🛑 Barge-in (Interrupt Speech)"):
        va.interrupt()
        st.warning("Assistant speech interrupted.")

# Main Layout: 3 Columns
tab_detect, tab_convo, tab_scenarios, tab_classes = st.tabs([
    "🎯 Detection Simulator",
    "💬 Voice Query Testing",
    "🎬 Predefined Scenarios",
    "📚 17-Class Vocabulary",
])

# -----------------------------------------------------------------------------
# TAB 1: Detection Simulator
# -----------------------------------------------------------------------------
with tab_detect:
    st.subheader("Inject Simulated Detection Events")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### Single Object Injection")
        cls_choice = st.selectbox("Select Class (17 Model Classes)", options=MODEL_CLASSES)
        conf_val = st.slider("Confidence", min_value=0.10, max_value=1.0, value=0.92, step=0.01)
        pos_zone = st.radio("Horizontal Position", options=["center", "left", "right"], horizontal=True)
        is_imm = st.checkbox("Immediate Closeness (Critical Hazard Zone)", value=False)

        if st.button("🚀 Trigger Single Detection"):
            evt = MockDetectionProvider.get_single_detection_event(
                class_name=cls_choice,
                confidence=conf_val,
                position_zone=pos_zone,
                is_immediate=is_imm,
            )
            alerts = va.update(evt)
            st.session_state.event_log.append({
                "time": time.strftime("%H:%M:%S"),
                "class": cls_choice,
                "confidence": conf_val,
                "zone": pos_zone,
                "alerts_triggered": len(alerts),
                "phrases": [va.phrasebook.format_alert(a.obj.class_info, a.obj.position_zone, a.obj.is_immediate, lang=va.language_manager.active_language) for a in alerts],
            })
            if alerts:
                st.success(f"Alert Queued: '{va.phrasebook.format_alert(alerts[0].obj.class_info, alerts[0].obj.position_zone, alerts[0].obj.is_immediate, lang=va.language_manager.active_language)}'")
            else:
                st.info("Detection ingested; announcement suppressed by Delta Filter (unchanged state).")

        if st.button("🧹 Clear Scene Memory"):
            va.scene_memory.clear()
            st.warning("Scene memory cleared.")

    with col2:
        st.markdown("#### Raw JSON Event Ingestion")
        json_sample = {
            "schema_version": "1.0",
            "source": "simulated",
            "timestamp": time.time(),
            "frame_id": 1001,
            "frame_width": 640,
            "frame_height": 640,
            "detections": [
                {
                    "class_name": "downstairs",
                    "confidence": 0.94,
                    "bbox_xyxy": [200, 300, 440, 620]
                },
                {
                    "class_name": "person",
                    "confidence": 0.88,
                    "bbox_xyxy": [50, 150, 220, 580]
                }
            ]
        }
        json_input = st.text_area("JSON Detection Event", value=json.dumps(json_sample, indent=2), height=200)
        if st.button("📥 Submit JSON Event"):
            try:
                parsed = json.loads(json_input)
                evt = DetectionEvent.from_dict(parsed)
                alerts = va.update(evt)
                st.success(f"Processed {len(evt.detections)} objects. {len(alerts)} alerts triggered.")
            except Exception as e:
                st.error(f"Invalid JSON: {e}")

        st.markdown("#### Currently Visible in Scene Memory")
        curr_objs = va.scene_memory.get_current_objects()
        if curr_objs:
            data = [
                {
                    "Class": o.class_name,
                    "Zone": "Left" if o.position_zone == -1 else ("Right" if o.position_zone == 1 else "Center"),
                    "Tier": o.proximity_tier,
                    "Confidence": f"{o.confidence:.2f}",
                    "Danger": "⚠️ Yes" if o.is_danger else "No",
                }
                for o in curr_objs
            ]
            st.table(data)
        else:
            st.info("No active objects in scene memory (freshness window = 4s).")

# -----------------------------------------------------------------------------
# TAB 2: Voice Query Testing
# -----------------------------------------------------------------------------
with tab_convo:
    st.subheader("Multilingual Conversational Query Testing")
    st.write("Type a question as if spoken into the microphone. The assistant uses intent recognition and retrieves current scene memory.")

    col_q1, col_q2 = st.columns([2, 1])

    with col_q1:
        # Sample prompt quick buttons
        st.write("**Quick Query Suggestions:**")
        cols = st.columns(3)
        with cols[0]:
            if st.button("🇬🇧 What is in front of me?"):
                st.session_state.current_query = "What is in front of me?"
            if st.button("🇬🇧 Are there any stairs?"):
                st.session_state.current_query = "Are there any stairs?"
        with cols[1]:
            if st.button("🇮🇳 मेरे सामने क्या है?"):
                st.session_state.current_query = "मेरे सामने क्या है?"
            if st.button("🇮🇳 क्या आगे कोई गड्ढा है?"):
                st.session_state.current_query = "क्या आगे कोई गड्ढा है?"
        with cols[2]:
            if st.button("🚩 माझ्या समोर काय आहे?"):
                st.session_state.current_query = "माझ्या समोर काय आहे?"
            if st.button("🚩 पुढे पायऱ्या आहेत का?"):
                st.session_state.current_query = "पुढे पायऱ्या आहेत का?"

        default_text = st.session_state.get("current_query", "What is in front of me?")
        user_input = st.text_input("Enter Query (English, Hindi, or Marathi):", value=default_text)

        if st.button("💬 Ask Smart Sight"):
            if user_input.strip():
                turn = va.ask(user_input)
                st.session_state.conversation_history.insert(0, turn)

    with col_q2:
        st.markdown("#### Latest Interaction")
        if st.session_state.conversation_history:
            last = st.session_state.conversation_history[0]
            st.write(f"**Query:** {last.user_query}")
            st.write(f"**Language Detected:** `{last.detected_language}`")
            st.write(f"**Intent Matched:** `{last.matched_intent}`")
            st.success(f"**Assistant:** {last.response_text}")
            st.caption(f"⏱️ Response Latency: {last.latency_ms:.2f} ms")

    st.write("---")
    st.markdown("#### Conversation History")
    for item in st.session_state.conversation_history[:5]:
        with st.expander(f"'{item.user_query}' -> {item.response_text[:40]}..."):
            st.write(f"**Query:** {item.user_query}")
            st.write(f"**Response:** {item.response_text}")
            st.write(f"**Language:** `{item.response_language}` | **Intent:** `{item.matched_intent}` | **Latency:** `{item.latency_ms:.2f} ms`")

# -----------------------------------------------------------------------------
# TAB 3: Predefined Scenarios
# -----------------------------------------------------------------------------
with tab_scenarios:
    st.subheader("Replay Dynamic Walkthrough Scenarios")
    scenario = st.selectbox("Select Scenario", options=PREDEFINED_SCENARIOS)

    if st.button("▶️ Play Full Scenario"):
        frames = MockDetectionProvider.get_scenario_frames(scenario)
        progress = st.progress(0)
        status_box = st.empty()

        for idx, frame in enumerate(frames):
            alerts = va.update(frame)
            active_l = va.language_manager.active_language
            spoken = [va.phrasebook.format_alert(a.obj.class_info, a.obj.position_zone, a.obj.is_immediate, lang=active_l) for a in alerts]
            status_box.markdown(f"**Frame {frame.frame_id}/{len(frames)}**: {', '.join(spoken) if spoken else '(No new alert)'}")
            progress.progress((idx + 1) / len(frames))
            time.sleep(0.4)
        st.success(f"Scenario '{scenario}' replay completed.")

# -----------------------------------------------------------------------------
# TAB 4: 17-Class Vocabulary
# -----------------------------------------------------------------------------
with tab_classes:
    st.subheader("Authoritative 17-Class Vocabulary Reference")
    st.write("Directly matched to YOLOv8n `config/labels.txt` and `config/model_config.json`.")

    table_data = []
    for cls_name in MODEL_CLASSES:
        info = get_class_info(cls_name)
        table_data.append({
            "Class ID": info.class_id,
            "Model Identifier": info.name,
            "English (EN)": info.en_name,
            "Hindi (HI)": info.hi_name,
            "Marathi (MR)": info.mr_name,
            "Severity": f"P{info.severity} ({'Hazard' if info.is_danger else 'Obstacle'})",
            "Default Status": "Ignored" if info.is_ignored_by_default else "Active",
            "Min Conf": f"{info.min_confidence:.2f}",
        })
    st.dataframe(table_data, use_container_width=True)

