# export_tflite/export_litert.py - builds the .tflite (LiteRT) files. Needs LINUX x86_64 (Colab / Kaggle / WSL).
# Usage (from the package folder):
#   pip install ultralytics
#   python export_tflite/export_litert.py models/source/smartglasses_yolov8n_640.pt models/tflite
import platform, shutil, sys
from pathlib import Path

if platform.system() != "Linux":
    sys.exit("LiteRT export only works on Linux x86_64 / macOS. Run this in Colab, Kaggle or WSL.")
from ultralytics import YOLO

pt = Path(sys.argv[1])
out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "models/tflite")
out_dir.mkdir(parents=True, exist_ok=True)

# fp32: main file (runs in half precision on a phone GPU delegate). w8a32: smaller, int8 weights, no calibration data needed.
for tag, kw in (("fp32", {}), ("w8a32", {"quantize": "w8a32"})):
    try:
        res = Path(YOLO(str(pt)).export(format="litert", imgsz=640, **kw))
        src = res if res.suffix == ".tflite" else next(res.rglob("*.tflite"))
        shutil.copy2(src, out_dir / f"smartglasses_yolov8n_640_{tag}.tflite")
        print("[ok]    ", tag)
    except Exception as e:
        print("[FAILED]", tag, type(e).__name__, str(e)[:300])
print(sorted(p.name for p in out_dir.glob("*.tflite")))
