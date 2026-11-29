#!/usr/bin/env bash
# Run ON the Radxa Zero 3W (Radxa OS / Debian). Needs internet. Takes a few minutes.
set -e
sudo apt update
sudo apt install -y python3-venv python3-pip
python3 -m venv ~/sg_env
source ~/sg_env/bin/activate
pip install --upgrade pip
pip install numpy opencv-python-headless onnxruntime
python -c "import numpy, cv2, onnxruntime; print('OK: numpy', numpy.__version__, '| opencv', cv2.__version__, '| onnxruntime', onnxruntime.__version__)"

# Optional: NPU runtime, only needed for .rknn models. It must match the version used for the conversion.
pip install rknn-toolkit-lite2 || echo "NOTE: install the rknn-toolkit-lite2 wheel manually (see README, Option B)"
echo
echo "Setup finished. Next:  source ~/sg_env/bin/activate"
