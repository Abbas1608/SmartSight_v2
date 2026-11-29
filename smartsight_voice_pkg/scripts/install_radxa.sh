#!/usr/bin/env bash
# Run ON the Radxa Zero 3W (Debian/Armbian). Usage: bash scripts/install_radxa.sh
set -euo pipefail
cd "$(dirname "$0")/.."
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential cmake alsa-utils espeak-ng
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
echo
echo "== audio devices (note the USB DAC card number; put it in config.yaml -> audio.device as plughw:<card>,0) =="
aplay -l || true
echo
echo "Next:"
echo "  1) bash scripts/download_voice.sh          # Piper voice"
echo "  2) python -m smartsight_voice selftest     # you should hear 'Stop, table in front.'"
echo "  3) python -m smartsight_voice prebuild     # one-off: pre-render alerts (instant playback later)"
echo "  4) bash scripts/download_models.sh && pip install llama-cpp-python   # optional small LLM"
