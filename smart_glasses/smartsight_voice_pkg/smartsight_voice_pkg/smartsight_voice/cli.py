"""Command line:  python -m smartsight_voice <command> [options]

  selftest    check TTS / LLM / audio and speak a test sentence
  say TEXT    speak a sentence with the configured voice (voice tuning)
  sim         replay a built-in or JSONL scenario through the whole pipeline
  repl        play a scenario in the background and type questions to Dexter
  run         production daemon: receive detections over UDP (or stdin) and speak
  prebuild    pre-render every templated phrase into cache/ (do this once at install time)
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from .app import VoiceAssistant
from .config import load_config, resolve_path
from .phrasebook import PhraseBook
from .sim import FPS, SCENARIOS
from .sources import UdpSource, read_jsonl
from .tts import make_tts, prebuild


def _cfg(args) -> Dict[str, Any]:
    ov: Dict[str, Any] = {"tts": {}, "audio": {}, "llm": {}}
    if getattr(args, "engine", None):
        ov["tts"]["engine"] = args.engine
    if getattr(args, "sink", None):
        ov["audio"]["sink"] = args.sink
    if getattr(args, "wav_dir", None):
        ov["audio"]["wav_dir"] = args.wav_dir
    if getattr(args, "llm", None):
        ov["llm"]["backend"] = args.llm
    if getattr(args, "voice", None):
        ov["tts"]["voice_model"] = args.voice
    return load_config(args.config, ov)


def _frames(args) -> List:
    if getattr(args, "file", None):
        out = []
        with open(args.file) as f:
            for line in f:
                if line.strip():
                    m = json.loads(line)
                    out.append((m.get("t", 0.0), m.get("detections", [])))
        return out
    return SCENARIOS[args.scenario]()


def cmd_selftest(args) -> int:
    cfg = _cfg(args)
    print("== SmartSight voice self-test ==")
    try:
        tts = make_tts(cfg, fallback=False)
        print("TTS engine : %s  (sample rate %s Hz)  OK" % (tts.name, tts.sample_rate))
    except Exception as e:
        print("TTS engine : %s FAILED -> %s" % (cfg["tts"]["engine"], e))
        print("             falling back; see docs/TTS_GUIDE.md")
        tts = make_tts(cfg)
    va = VoiceAssistant(cfg, tts=tts)
    print("LLM        : %s" % (type(va.llm.backend).__name__ + (" (ready)" if va.llm.available else " (template-only mode)")))
    va.start(greet=False)
    va.say("Stop, table in front.", priority=0)
    va.arbiter.wait_idle(20)
    print("spoken     : 'Stop, table in front.'  (you should have heard it in the earphones)")
    va.stop()
    return 0


def cmd_say(args) -> int:
    cfg = _cfg(args)
    va = VoiceAssistant(cfg)
    va.start(greet=False)
    va.say(args.text, priority=1, ttl=60)
    va.arbiter.wait_idle(60)
    va.stop()
    return 0


def _play(va: VoiceAssistant, frames: List, fast: bool, stop: Optional[threading.Event] = None) -> None:
    t0 = time.monotonic()
    for t, dets in frames:
        if stop is not None and stop.is_set():
            return
        if not fast:
            delay = t - (time.monotonic() - t0)
            if delay > 0:
                time.sleep(delay)
        for u in va.update(dets, now=t):
            print("[t=%4.1fs] P%d  %s" % (t, u.priority, u.text), flush=True)


def cmd_sim(args) -> int:
    cfg = _cfg(args)
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    va = VoiceAssistant(cfg)
    va.start(greet=False)
    for n in names:
        args.scenario = n
        print("\n=== scenario: %s ===" % n)
        va.filter.__init__(va.cfg)              # fresh state per scenario
        _play(va, _frames(args), args.fast)
        va.arbiter.wait_idle(20)
    va.stop()
    return 0


def cmd_repl(args) -> int:
    cfg = _cfg(args)
    va = VoiceAssistant(cfg)
    va.start()
    stop = threading.Event()
    frames = _frames(args)

    def loop():
        while not stop.is_set():
            va.filter.__init__(va.cfg)
            _play(va, frames, False, stop)

    threading.Thread(target=loop, daemon=True).start()
    print("Type a question for Dexter (e.g. 'what is around me', 'is the path clear', 'quiet'). Ctrl-D to exit.")
    try:
        for line in sys.stdin:
            line = line.strip()
            if line:
                print("Dexter:", va.ask(line), flush=True)
    finally:
        stop.set()
        va.stop()
    return 0


def cmd_run(args) -> int:
    cfg = _cfg(args)
    va = VoiceAssistant(cfg)
    va.start()
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *a: done.set())
    signal.signal(signal.SIGINT, lambda *a: done.set())
    if args.source == "udp":
        src = UdpSource(va, args.port)
        src.start()
        print("listening for detections on udp://127.0.0.1:%d" % args.port, flush=True)
        done.wait()
        src.stop()
    elif args.source == "stdin":
        read_jsonl(va, sys.stdin)
        va.arbiter.wait_idle(30)
    else:
        _play(va, _frames(args), args.fast)
        va.arbiter.wait_idle(30)
    va.stop()
    return 0


def cmd_prebuild(args) -> int:
    cfg = _cfg(args)
    engine = make_tts(cfg, fallback=False)
    phrases = PhraseBook(cfg).enumerate_phrases("all" if args.all else "core")
    cache_dir = resolve_path(cfg, cfg["tts"]["cache_dir"])
    print("rendering %d phrases with %s into %s ..." % (len(phrases), engine.name, cache_dir))
    n = prebuild(engine, phrases, cache_dir)
    print("done: %d new phrases rendered." % n)
    return 0


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="smartsight_voice", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default=None, help="path to config.yaml")
    p.add_argument("--engine", choices=["piper", "sherpa", "espeak", "dryrun"], help="override tts.engine")
    p.add_argument("--sink", choices=["aplay", "sounddevice", "wav", "dryrun"], help="override audio.sink")
    p.add_argument("--wav-dir", help="folder for --sink wav")
    p.add_argument("--voice", help="override tts.voice_model")
    p.add_argument("--llm", choices=["llama_cpp", "server", "none"], help="override llm.backend")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest").set_defaults(fn=cmd_selftest)
    s = sub.add_parser("say"); s.add_argument("text"); s.set_defaults(fn=cmd_say)
    for name, fn in (("sim", cmd_sim), ("repl", cmd_repl)):
        s = sub.add_parser(name)
        s.add_argument("--scenario", default="walk_to_table" if name == "repl" else "all",
                       choices=list(SCENARIOS) + (["all"] if name == "sim" else []))
        s.add_argument("--file", help="JSONL file of detections instead of a built-in scenario")
        s.add_argument("--fast", action="store_true", help="do not wait real-time between frames")
        s.set_defaults(fn=fn)
    s = sub.add_parser("run")
    s.add_argument("--source", choices=["udp", "stdin", "sim"], default="udp")
    s.add_argument("--port", type=int, default=5005)
    s.add_argument("--scenario", default="walk_to_table", choices=list(SCENARIOS))
    s.add_argument("--file"); s.add_argument("--fast", action="store_true")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("prebuild"); s.add_argument("--all", action="store_true", help="every class (bigger cache)"); s.set_defaults(fn=cmd_prebuild)
    args = p.parse_args(argv)
    sys.exit(args.fn(args))
