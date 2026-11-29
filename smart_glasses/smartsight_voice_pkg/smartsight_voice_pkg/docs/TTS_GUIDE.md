# TTS voice guide — getting a proper voice into the earphones

The voice is a **drop-in slot**: one line in `config.yaml` (`tts.voice_model`). Nothing in the code changes when you change the voice.

```yaml
tts:
  engine: piper
  voice_model: voices/en_US-lessac-medium.onnx   # <- your voice goes here
  speed: 1.0
```

## 1. Which engine

| Engine | Quality | RAM | Notes |
|---|---|---|---|
| `piper` (default) | Natural, neural | ~60–90 MB | `pip install piper-tts`. Tested here with a real voice. |
| `sherpa` | Same Piper voices | ~50 MB | Needs `pip install "sherpa-onnx<2"`. **sherpa-onnx 2.x removed the espeak front-end**, so Piper voices fail to load on 2.x (the code tells you so). Tested with 1.13.8. |
| `espeak` | Robotic | ~5 MB | `sudo apt install espeak-ng`. Emergency fallback; also a good first-boot sanity test. |
| `dryrun` | none | 0 | Prints text. For laptops/CI. |

If the configured engine or voice is missing, the assistant falls back to `espeak`, then `dryrun`, and **never crashes**.

## 2. Pick a voice (English)

Browse samples: <https://rhasspy.github.io/piper-samples/>. Download: `bash scripts/download_voice.sh <name>`.

| Voice | Size | Character | When |
|---|---|---|---|
| `en_US-lessac-medium` | ~63 MB | Clear, neutral, slightly formal | **Best default** for alerts |
| `en_US-ryan-medium` | ~63 MB | Male, warm | Longer Dexter answers |
| `en_US-amy-medium` | ~63 MB | Female, friendly | |
| `en_GB-alba-medium` | ~63 MB | Scottish female | |
| `en_US-lessac-low` / `amy-low` | ~20 MB | Faster synth, a bit muffled | If synthesis is too slow on the Radxa |
| `*-high` | ~110 MB | Best quality, slowest | Only with the phrase cache (below) |

Rule of thumb for a walking user in traffic: **clear and slightly fast beats beautiful**. Choose a voice with strong consonants (lessac), set `speed: 1.1`.

## 3. Test it, tune it (30 seconds each)

```bash
python -m smartsight_voice say "Careful, stairs going down in front."
python -m smartsight_voice --voice voices/en_US-ryan-medium.onnx say "Stop, table in front."
```

Tuning knobs (config.yaml → `tts`): `speed` (1.0–1.3), `noise_scale` (lower = more monotone/stable, 0.5–0.8), `noise_w` (rhythm variation, 0.6–0.9), `volume`.
Users can also say “faster / slower / louder / softer” — Dexter changes these live.

## 4. Audio output — the Radxa trap

* Find the USB DAC: `aplay -l` → e.g. `card 1: Device`. Set `audio.device: "plughw:1,0"`.
* **Always `plughw`, never `hw`.** Many USB-C DACs lock to 44.1/48 kHz; `plughw` resamples Piper's 22.05 kHz (or 16 kHz) transparently. (Same trap as #5 in SmarSight_V2.pdf.)
* Quick check without Python: `speaker-test -D plughw:1,0 -c 1 -t wav`.
* Open-ear audio: keep `volume` ≤ 1.2; raise it in the DAC mixer (`alsamixer -c 1`) instead of clipping.

## 5. Zero-latency alerts: the phrase cache (important)

Alerts are templated, so there are only ~1000 distinct sentences. Render them **once at install time**:

```bash
python -m smartsight_voice prebuild          # core hazards + common obstacles (~970 phrases, ~35–45 MB)
python -m smartsight_voice prebuild --all    # every class
```

At runtime each alert is then a file read (milliseconds) instead of neural synthesis (hundreds of ms on a Cortex-A55). Runtime never writes to the SD card (`tts.write_cache: false`), which fits the read-only-rootfs plan. Changing voice, speed, noise or volume changes the cache key — re-run `prebuild` after tuning.
Only novel sentences (multi-object combos, Dexter answers) are synthesized live; Piper streams sentence by sentence so speech starts after the first sentence.

## 6. Adding your own recorded voice / custom voice

* **Record your own voice** (30–60 min of clean speech) and fine-tune a Piper model: <https://github.com/OHF-Voice/piper1-gpl> (training docs). The result is a `.onnx` + `.onnx.json` — drop both in `voices/` and point `voice_model` at it.
* **Hindi / Marathi**: Piper has Hindi voices; for Marathi use a sherpa-onnx/MMS VITS model. You also need a translated phrase table: add a language to `STRINGS` in `phrasebook.py` (see docs/FEATURES.md).

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `Piper voice not found` | Path in `voice_model` is relative to the folder of config.yaml. Both `.onnx` and `.onnx.json` must exist. |
| `Invalid sample rate` / silence | Use `plughw:` not `hw:`. |
| Crackling / underruns when YOLO runs | Lower `tts.num_threads`, use a `-low` voice, run `prebuild`, `Nice=-5` in the service. |
| First alert after boot is slow | Model load (~1 s). `selftest` at boot warms it; the service already speaks “SmartSight ready.” on start. |
| Voice too quiet outdoors | `alsamixer -c 1` first, then `tts.volume: 1.3`. |
| `sherpa-onnx 2.x has no espeak front-end` | `pip install "sherpa-onnx<2"` or use `engine: piper`. |
