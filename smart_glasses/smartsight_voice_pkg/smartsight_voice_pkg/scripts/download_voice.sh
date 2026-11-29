#!/usr/bin/env bash
# Downloads a Piper voice into voices/.  Usage: bash scripts/download_voice.sh [voice_name]
# Voice names:  https://huggingface.co/rhasspy/piper-voices  (e.g. en_US-lessac-medium, en_US-ryan-medium, en_GB-alba-medium)
set -euo pipefail
cd "$(dirname "$0")/.."
V="${1:-en_US-lessac-medium}"
mkdir -p voices
LANG_FULL="${V%%-*}"; LANG_SHORT="${LANG_FULL%%_*}"; REST="${V#*-}"; NAME="${REST%-*}"; QUAL="${REST##*-}"
BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/${LANG_SHORT}/${LANG_FULL}/${NAME}/${QUAL}/${V}"
echo "Downloading $V ..."
if curl -fL -o "voices/${V}.onnx" "${BASE}.onnx" && curl -fL -o "voices/${V}.onnx.json" "${BASE}.onnx.json"; then
  echo "OK -> voices/${V}.onnx   (set tts.voice_model in config.yaml)"
else
  echo "Hugging Face download failed. Alternative (GitHub mirror of the same Piper voices):"
  echo "  curl -L -O https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-${V}.tar.bz2"
  echo "  tar xf vits-piper-${V}.tar.bz2 -C voices/ && mv voices/vits-piper-${V}/* voices/ "
  exit 1
fi
