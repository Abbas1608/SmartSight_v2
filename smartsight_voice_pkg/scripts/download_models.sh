#!/usr/bin/env bash
# Downloads a small GGUF LLM for the Radxa CPU into models/.  Usage: bash scripts/download_models.sh [smollm2|qwen]
# If a URL 404s (repos get renamed), open the repo page in a browser and pick the Q4_K_M file manually.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
case "${1:-smollm2}" in
  smollm2) URL="https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf";;
  qwen)    URL="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf";;
  *) echo "usage: $0 [smollm2|qwen]"; exit 1;;
esac
curl -fL -o "models/$(basename "$URL")" "$URL"
echo "Saved to models/$(basename "$URL") - set llm.model_path in config.yaml if you changed model."
