# Extra features worth adding (ranked)

Effort: S = hours, M = a day or two, L = a week. “Needs” = what it depends on.

## Do these first (high value for a blind user, low effort)

| # | Feature | Why | Effort | Needs |
|---|---|---|---|---|
| 1 | **Audio beacons / earcons**: a short tick whose pitch rises as an obstacle gets closer, panned left/right (stereo) | Conveys distance and side in ~50 ms, no words. Words for the first warning, sound for the follow-up | M | stereo DAC; tiny sine generator in the sink |
| 2 | **Verbosity profiles** (“minimal / normal / detailed”) by voice or button | Experienced users want less talk; first-timers want more | S | config already has the knobs (`max_items`, `speak_max_proximity`) |
| 3 | **Real distance** from a depth model (MiDaS-small) or a VL53L1X ToF sensor → fills `distance_m` | Replaces bbox guesswork; the assistant already accepts it | M | sensor on I²C or depth model (NPU is busy: run depth on CPU at 2–3 Hz) |
| 4 | **Head-pitch compensation** with an MPU6050 IMU | PDF trap #4: bbox geometry is wrong when the head tilts. Correct the proximity tier with pitch | M | IMU on I²C |
| 5 | **Calibrate closeness** per wearer (a small `calibrate` script to add: stand at 1 m / 2 m / 4 m from a box, record its bbox, write the thresholds to config.yaml) | Makes the tier thresholds yours, not defaults | S | — |
| 6 | **Repeat / “say that again”, quiet / resume, louder / slower** by voice | Already implemented in Dexter; wire the PTT button to `interrupt()` | S | STT hookup |

## Navigation & safety

| # | Feature | Effort |
|---|---|---|
| 7 | **Traffic-light colour + crossing assist** (“Red light. Crossing ahead.”) — needs colour classifier on the ROI | M |
| 8 | **Path guidance**: “Clear on your left, move left” — pick the free corridor from the detection map | M |
| 9 | **Moving-vs-static awareness** from the tracker: “Person walking toward you”, “Car moving away” | M |
| 10 | **Fall / emergency**: IMU free-fall detection → “Are you okay?” → no reply in 10 s → send location to a contact (Wi-Fi/phone hotspot) | L |
| 11 | **GPS / turn-by-turn** via a phone over Bluetooth or a GPS module: “In 20 metres turn left” | L |
| 12 | **Geofenced reminders**: “You are near the college gate” | M |
| 13 | **Low-light warning**: camera mean brightness low → “It is very dark, detection may be unreliable” | S |
| 14 | **Self-health announcements**: lens blocked / camera frozen / NPU not responding → spoken warning (the arbiter already supports P1 system messages) | S |

## Assistant (Dexter) features

| # | Feature | Effort |
|---|---|---|
| 15 | **Read text on demand** (“read this sign”) → Tesseract ROI OCR → P3 speech with sentence streaming | M (OCR path exists in the PDF architecture) |
| 16 | **Currency / colour / medicine-label readers** (“what colour is this shirt?”) | M |
| 17 | **Face / known-person recognition** (“Samar is in front of you”) with on-device embeddings and consent | L |
| 18 | **Place memory**: “Remember this place as ‘lab door’” → later “Where is the lab door?” via visual fingerprints | L |
| 19 | **Time, date, weather, alarms** (“Remind me in 10 minutes”) | S |
| 20 | **Emotion/urgency-aware tone** (SenseVoice reports tone): shorter, calmer answers when the user sounds stressed | M |

## Language & voice

| # | Feature | Effort |
|---|---|---|
| 21 | **Hindi + Marathi alerts**: add `STRINGS["hi"]` / `["mr"]` in `phrasebook.py` (same keys), plus a matching voice (Piper Hindi voice; Marathi via MMS/sherpa VITS). THIRD EYE targets en/hi/mr too, so you can reuse that wording | M |
| 22 | **Two voices**: one for hazards (crisp, higher pitch), one for Dexter (warmer) → user knows by sound whether it is a warning or an answer. Two cached engines, ~+60 MB | S–M |
| 23 | **Spatial audio**: pan the alert to the object’s side (needs stereo output and a pan step in the sink) | M |
| 24 | **Haptic buzz** (coin motor on a GPIO) for P0 so warnings work even in loud traffic or with earphones out | S |
| 25 | **Noise-adaptive volume**: mic RMS → auto gain on the DAC | M |

## Engineering / product

| # | Feature | Effort |
|---|---|---|
| 26 | **Black-box log + replay**: the event log already records every spoken alert; add detections too and replay with `sim --file` to debug “why did it say that?” | S |
| 27 | **Phone companion app** (Flutter, you already build these): settings, voice choice, battery, event log over Wi-Fi/BLE | L |
| 28 | **Over-the-air phrase/vocab updates**: `vocab.py` + phrase packs as a JSON the app can push | M |
| 29 | **Metrics**: time-from-detection-to-first-audio, alert counts per minute, dropped-stale count → tune delta filter | S |
| 30 | **Field-test mode**: voice command “mark that” stores the last 5 s of detections to a file for later labelling → improves your CVAT dataset | S |

### Suggested order for the project demo
1 → 5 → 14 → 21 → 9 → 15, then 1’s earcons. That gives a clear story: *smart words for the first warning, sound for the follow-up, health self-checks, Indian-language support, and “read this sign”.*

### Adding another language (how)
`phrasebook.py` → `STRINGS = {"en": {...}}`. Copy the `"en"` block to e.g. `"hi"`, translate every value (keep `{n}` / `{where}` placeholders), translate object names in `vocab.py` (add a `name_hi` field or a second dict), then `PhraseBook(cfg, lang="hi")` and use a Hindi voice. Word order differs (Hindi puts the verb last): adjust `_sentence` per language if needed.
