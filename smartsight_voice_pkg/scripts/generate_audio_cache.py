"""Script to pre-generate multilingual audio cache for instant, zero-latency alerts.

Generates 17 classes x 3 languages (EN, HI, MR) x 3 positions + common system alerts.
Zero runtime synthesis overhead.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from multilingual.vocab import MODEL_CLASSES, get_class_info
from multilingual.phrasebook import PhraseBook, POS_LEFT, POS_CENTER, POS_RIGHT
from speech.audio_cache import AudioCache, get_cache_key
from speech.tts import WindowsSpeechTTS, DryRunTTS


def generate_audio_cache(output_dir: str = "assets/audio_cache", use_windows_tts: bool = True):
    print("=================================================================")
    print(" SMART SIGHT - MULTILINGUAL AUDIO CACHE GENERATOR")
    print("=================================================================")
    os.makedirs(output_dir, exist_ok=True)
    cache = AudioCache(cache_dir=output_dir, in_memory=False)
    phrasebook = PhraseBook()

    # Select renderer
    if use_windows_tts and os.name == "nt":
        tts = WindowsSpeechTTS(cache=cache)
        print("Using Renderer: Windows Speech (Offline SAPI/PowerShell)")
    else:
        tts = DryRunTTS(cache=cache)
        print("Using Renderer: DryRun PCM Tone Synthesizer")

    languages = ["en", "hi", "mr"]
    positions = [POS_CENTER, POS_LEFT, POS_RIGHT]

    phrases_to_render = []

    # 1. Obstacle announcements (17 classes x 3 languages x 3 positions)
    for cls_name in MODEL_CLASSES:
        info = get_class_info(cls_name)
        for lang in languages:
            for pos in positions:
                # Normal alert
                text_normal = phrasebook.format_alert(info, position=pos, is_immediate=False, lang=lang)
                phrases_to_render.append((text_normal, lang, f"{cls_name}:{pos}"))
                # Immediate alert if danger class
                if info.is_danger:
                    text_imm = phrasebook.format_alert(info, position=pos, is_immediate=True, lang=lang)
                    phrases_to_render.append((text_imm, lang, f"{cls_name}:{pos}:imm"))

    # 2. System and conversational status phrases
    for lang in languages:
        phrases_to_render.append((phrasebook.format_no_detection_info(lang), lang, "no_detection"))
        phrases_to_render.append((phrasebook.format_language_switched(lang), lang, f"lang_switched_{lang}"))
        phrases_to_render.append((phrasebook.format_startup(lang), lang, "startup"))
        phrases_to_render.append((phrasebook.format_auto_language_set(lang), lang, "auto_mode"))

    # Deduplicate
    unique_phrases = []
    seen = set()
    for item in phrases_to_render:
        key = (item[0], item[1])
        if key not in seen:
            seen.add(key)
            unique_phrases.append(item)

    print(f"Total phrases to pre-render: {len(unique_phrases)}")
    rendered = 0
    skipped = 0
    t0 = time.time()

    fallback_dryrun = DryRunTTS()

    for idx, (text, lang, tag) in enumerate(unique_phrases, start=1):
        cache_key = get_cache_key(text, lang)
        wav_file = os.path.join(output_dir, f"{cache_key}.wav")

        if os.path.exists(wav_file) and os.path.getsize(wav_file) > 100:
            skipped += 1
            continue

        # Try rendering
        result = None
        try:
            result = tts.render_wav(text, lang)
        except Exception:
            result = None

        if result is None:
            # Fallback to pure PCM tone synthesis so file is guaranteed valid WAV
            result = fallback_dryrun.render_wav(text, lang)

        if result:
            pcm, sr = result
            cache.put(text, pcm, sr, lang=lang)
            rendered += 1

        if idx % 20 == 0 or idx == len(unique_phrases):
            print(f"  [{idx}/{len(unique_phrases)}] Rendered: {rendered}, Existing: {skipped}")

    elapsed = time.time() - t0
    print(f"\nDone! Pre-rendered {rendered} assets ({skipped} already cached) in {elapsed:.2f}s.")
    print(f"Assets stored in: {os.path.abspath(output_dir)}")
    return rendered + skipped


if __name__ == "__main__":
    generate_audio_cache()

