"""Smart Sight - Main Application CLI Entry Point."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time

# Ensure UTF-8 output on Windows consoles to prevent cp1252 UnicodeEncodeError with Devanagari
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from smart_sight import SmartSightVoiceAssistant
from detection.mock_provider import MockDetectionProvider, PREDEFINED_SCENARIOS
from speech.tts import WindowsSpeechTTS, DryRunTTS
from speech.audio_cache import AudioCache
from speech.mic_input import MicInput
from speech.fast_voice import FastVoiceAssistant


def cmd_selftest(args):
    print("=================================================================")
    print(" SMART SIGHT - AUDIO & HARDWARE SELF-TEST")
    print("=================================================================")
    cache = AudioCache("assets/audio_cache")
    tts = WindowsSpeechTTS(cache) if os.name == "nt" else DryRunTTS(cache)
    va = SmartSightVoiceAssistant(tts=tts, cache=cache)
    va.start(greet=False)

    if getattr(args, "lang", None):
        va.switch_language(args.lang)
    print("TTS Engine        :", va.tts.name)
    print("Pre-cached Assets :", len(cache._ram_cache))

    print("\n1. Speaking in English: 'Smart Sight voice assistant is online and working.'")
    va.audio_manager.speak("Smart Sight voice assistant is online and working.", priority=0, language="en")
    va.audio_manager.wait_idle(timeout_s=5.0)

    print("2. Speaking hazard alert: 'Stop! Stairs going down ahead.'")
    va.audio_manager.speak("Stop! Stairs going down ahead. Please proceed carefully.", priority=0, language="en")
    va.audio_manager.wait_idle(timeout_s=5.0)

    print("3. Speaking in Hindi: 'स्मार्ट साइट तैयार है।'")
    va.audio_manager.speak("स्मार्ट साइट तैयार है।", priority=0, language="hi")
    va.audio_manager.wait_idle(timeout_s=5.0)

    print("4. Speaking in Marathi: 'स्मार्ट साईट सज्ज आहे.'")
    va.audio_manager.speak("स्मार्ट साईट सज्ज आहे.", priority=0, language="mr")
    va.audio_manager.wait_idle(timeout_s=5.0)

    print(f"\n[Test Complete] Total phrases spoken: {va.audio_manager.spoken_count}")
    print("If you heard the voice in your speakers or earphones, audio is 100% working!")
    va.stop()


def cmd_demo(args):
    print("=================================================================")
    print(" SMART SIGHT - MULTILINGUAL VOICE ASSISTANT DEMO")
    print("=================================================================")
    cache = AudioCache("assets/audio_cache")
    tts = DryRunTTS(cache) if args.dryrun else (WindowsSpeechTTS(cache) if os.name == "nt" else DryRunTTS(cache))
    va = SmartSightVoiceAssistant(tts=tts, cache=cache)
    va.start(greet=False)

    if getattr(args, "lang", None):
        va.switch_language(args.lang)

    print(f"\n[Active Language: {va.language_manager.active_language.upper()}]")
    print(f"Running Scenario: '{args.scenario}' (SIMULATED TEST DATA)...\n")

    frames = MockDetectionProvider.get_scenario_frames(args.scenario)
    for frame in frames:
        print(f"--- Frame #{frame.frame_id} (Detections: {[d.class_name for d in frame.detections]}) ---")
        alerts = va.update(frame)
        for a in alerts:
            pos = "Left" if a.obj.position_zone == -1 else ("Right" if a.obj.position_zone == 1 else "Center")
            spoken = va.phrasebook.format_alert(
                a.obj.class_info, a.obj.position_zone, a.obj.is_immediate, lang=va.language_manager.active_language
            )
            print(f"  [P{a.priority} Alert] {a.obj.class_name} @ {pos} ({a.reason}): \"{spoken}\"")
        time.sleep(0.1 if args.fast else 0.8)

    va.audio_manager.wait_idle(timeout_s=5.0)
    print("\nScenario completed successfully.")
    va.stop()


def _run_background_simulator(va, scenario: str, stop_event: threading.Event, speak_alerts: bool = False):
    """Background thread: continuously feeds simulated detections into scene memory."""
    from detection.mock_provider import MockDetectionProvider
    frames = MockDetectionProvider.get_scenario_frames(scenario)
    idx = 0
    while not stop_event.is_set():
        frame = frames[idx % len(frames)]
        va.update(frame, speak_alerts=speak_alerts)
        idx += 1
        # Feed a new frame every 2 seconds — matches typical camera cadence
        stop_event.wait(timeout=2.0)


def cmd_live(args):
    print("=================================================================")
    print(" SMART SIGHT - 100% HANDS-FREE FLUENT VOICE ASSISTANT")
    print("=================================================================")
    fast_voice = FastVoiceAssistant()
    if not fast_voice.is_available():
        print("[Error] PyAudio or SpeechRecognition unavailable. Run: pip install pyaudio SpeechRecognition")
        return

    simulate = getattr(args, "simulate", "indoor_obstacles")

    cache = AudioCache("assets/audio_cache")
    tts = DryRunTTS(cache) if args.dryrun else (WindowsSpeechTTS(cache) if os.name == "nt" else DryRunTTS(cache))
    va = SmartSightVoiceAssistant(tts=tts, cache=cache)
    va.start(greet=False)

    if getattr(args, "lang", None):
        va.switch_language(args.lang)

    # Start background detection simulation (SILENT mode - no constant interruptions!)
    stop_event = threading.Event()
    sim_thread = None
    if simulate:
        sim_thread = threading.Thread(
            target=_run_background_simulator,
            args=(va, simulate, stop_event, False),  # speak_alerts=False (silent background)
            daemon=True,
        )
        sim_thread.start()
        print(f"[SIM] Scene detection stream active: scenario='{simulate}' (auto-updates silently every 2s)")
        print("[SIM] To test other environments, pass:")
        print("      --simulate all_17_classes_sweep   (cycles through ALL 17-19 classes)")
        print("      --simulate traffic_crossing        (cars, buses, zebra crossing)")
        print("      --simulate indoor_obstacles        (chairs, tables, walls)")
        print("      --simulate pothole_hazard          (road potholes)")

    active_lang = va.language_manager.active_language
    print(f"\n[Active Language: {active_lang.upper()}]")

    # Callbacks for fluent voice interaction
    def on_wake():
        curr_lang = va.language_manager.active_language
        ack_map = {"en": "Yes?", "hi": "हाँ?"}
        ack = ack_map.get(curr_lang, "Yes?")
        print(f"-> Dexter: {ack}")
        va.audio_manager.speak(ack, priority=1, language=curr_lang)
        va.audio_manager.wait_idle(timeout_s=1.5)

    def on_query(query_text: str):
        turn = va.ask(query_text)
        print(f"-> Dexter [{turn.response_language}]: {turn.response_text} (Latency: {turn.latency_ms:.2f} ms)\n")
        va.audio_manager.wait_idle(timeout_s=5.0)

    try:
        fast_voice.run_fluent_loop(
            wake_detector=va.wake_word,
            on_wake=on_wake,
            on_query=on_query,
            get_active_lang=lambda: va.language_manager.active_language,
            stop_event=stop_event,
        )
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        stop_event.set()
        va.stop()
        print("\nHands-free voice assistant stopped.")


def cmd_repl(args):
    print("=================================================================")
    print(" SMART SIGHT - INTERACTIVE CONVERSATIONAL REPL")
    print("=================================================================")

    mic = MicInput()
    voice_available = mic.is_available()

    simulate = getattr(args, "simulate", None)

    print("Type your questions in English, Hindi, or Marathi.")
    if voice_available:
        print("  *** VOICE INPUT IS ACTIVE ***")
        print("  Press Enter on an EMPTY line  -> microphone activates -> SPEAK your query")
    else:
        print("  (Voice input unavailable - type only. Run: pip install SpeechRecognition pyaudio)")
    print()
    print("Commands:")
    print("  'detect <class>'  : Inject simulated object (e.g. 'detect downstairs')")
    print("  'clear'           : Clear scene memory")
    print("  'status'          : Print assistant status")
    print("  'voice on/off'    : Enable or disable microphone input")
    print("  'exit' / 'quit'   : Quit REPL\n")

    cache = AudioCache("assets/audio_cache")
    tts = DryRunTTS(cache) if args.dryrun else (WindowsSpeechTTS(cache) if os.name == "nt" else DryRunTTS(cache))
    va = SmartSightVoiceAssistant(tts=tts, cache=cache)
    va.start(greet=False)

    if getattr(args, "lang", None):
        va.switch_language(args.lang)

    # Start background detection simulator if requested
    stop_sim = threading.Event()
    sim_thread = None
    if simulate:
        sim_thread = threading.Thread(
            target=_run_background_simulator,
            args=(va, simulate, stop_sim),
            daemon=True,
        )
        sim_thread.start()
        print(f"[SIM] Background detection simulator running: scenario='{simulate}'")
        print(f"[SIM] Scene auto-updates every 2 s. Ask questions freely!\n")
        time.sleep(2.5)  # Give simulator a moment to populate the scene

    voice_enabled = voice_available
    if getattr(args, "novoice", False):
        voice_enabled = False

    try:
        while True:
            lang = va.language_manager.active_language
            mode = va.language_manager.mode
            mic_indicator = "mic" if voice_enabled else "kbd"
            sim_indicator = f" [SIM:{simulate}]" if simulate else ""
            user_in = input(f"[SmartSight {lang.upper()}:{mode.upper()}{sim_indicator}] > ").strip()

            # Empty line -> activate microphone
            if not user_in:
                if voice_enabled:
                    spoken = mic.listen(lang_code=lang)
                    if spoken:
                        user_in = spoken
                    else:
                        print("  (Nothing transcribed - try again or type your query.)")
                        continue
                else:
                    continue

            # Built-in commands
            if user_in.lower() in ("exit", "quit", "q"):
                break

            if user_in.lower().startswith("detect "):
                cls_name = user_in.split(maxsplit=1)[1].strip()
                for _ in range(2):
                    evt = MockDetectionProvider.get_single_detection_event(cls_name, is_immediate=True)
                    alerts = va.update(evt)
                print(f"-> Injected simulated '{cls_name}'. Alerts queued: {len(alerts)}")
                print(f"   Scene contains: {[o.class_name for o in va.scene_memory.get_current_objects()]}")
                continue

            if user_in.lower() == "clear":
                va.scene_memory.clear()
                print("-> Scene memory cleared.")
                continue

            if user_in.lower() == "status":
                import pprint
                status = va.get_status()
                pprint.pprint(status)
                continue

            if user_in.lower() in ("voice on", "voice enable"):
                if voice_available:
                    voice_enabled = True
                    print("-> Voice input ENABLED. Press Enter on empty line to speak.")
                else:
                    print("-> Voice input unavailable. Run: pip install SpeechRecognition pyaudio")
                continue

            if user_in.lower() in ("voice off", "voice disable"):
                voice_enabled = False
                print("-> Voice input DISABLED. Type your queries.")
                continue

            # Normal query -> assistant
            turn = va.ask(user_in)
            print(f"-> Dexter [{turn.response_language}]: {turn.response_text} (Latency: {turn.latency_ms:.2f} ms)")

    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        stop_sim.set()
        va.stop()
        print("\nExited.")


def cmd_dashboard(args):
    print("Starting Streamlit Dashboard on local server...")
    subprocess.run(["streamlit", "run", "dashboard/app.py"])


def cmd_benchmark(args):
    from scripts.benchmark_speech import run_benchmarks
    run_benchmarks()


def cmd_cache(args):
    from scripts.generate_audio_cache import generate_audio_cache
    generate_audio_cache()


def main():
    parser = argparse.ArgumentParser(prog="smart_sight", description="Smart Sight Multilingual Voice Assistant CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # selftest
    p_st = sub.add_parser("selftest", help="Run audio speech playback self-test")
    p_st.set_defaults(func=cmd_selftest)

    # demo
    p_demo = sub.add_parser("demo", help="Run simulated detection scenarios")
    p_demo.add_argument("--scenario", choices=PREDEFINED_SCENARIOS, default="stairs_approach")
    p_demo.add_argument("--dryrun", action="store_true", help="Print audio to console without sound playback")
    p_demo.add_argument("--fast", action="store_true", help="Skip real-time delay between frames")
    p_demo.set_defaults(func=cmd_demo)

    # live (100% hands-free wake-word mode)
    p_live = sub.add_parser("live", help="100% hands-free voice assistant listening for 'Hey Smart Sight'")
    p_live.add_argument("--dryrun", action="store_true", help="Print audio without speaking")
    p_live.add_argument("--lang", choices=["en", "hi", "mr"], default=None, help="Set active language (en, hi, mr)")
    p_live.add_argument(
        "--simulate",
        choices=PREDEFINED_SCENARIOS,
        default="indoor_obstacles",
        help="Detection scenario to stream in background (default: indoor_obstacles)",
    )
    p_live.set_defaults(func=cmd_live)

    # repl
    p_repl = sub.add_parser("repl", help="Interactive terminal query interface")
    p_repl.add_argument("--dryrun", action="store_true", help="Print audio to console")
    p_repl.add_argument("--novoice", action="store_true", help="Disable microphone input (text-only mode)")
    p_repl.add_argument("--lang", choices=["en", "hi", "mr"], default=None, help="Set active language (en, hi, mr)")
    p_repl.add_argument(
        "--simulate",
        choices=PREDEFINED_SCENARIOS,
        default=None,
        metavar="SCENARIO",
        help=(
            "Auto-run a background detection simulator (no need to 'detect' manually). "
            f"Choices: {', '.join(PREDEFINED_SCENARIOS)}"
        ),
    )
    p_repl.set_defaults(func=cmd_repl)

    # dashboard
    p_dash = sub.add_parser("dashboard", help="Launch Streamlit development dashboard")
    p_dash.set_defaults(func=cmd_dashboard)

    # benchmark
    p_bm = sub.add_parser("benchmark", help="Run latency and performance benchmarks")
    p_bm.set_defaults(func=cmd_benchmark)

    # cache
    p_cache = sub.add_parser("cache", help="Generate or regenerate multilingual audio cache")
    p_cache.set_defaults(func=cmd_cache)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
