# make_radxa_package.py
# Builds SmartGlasses_Radxa_Package/ (+ .zip) for the person who installs the model on the Radxa Zero 3W.
# Put this file in C:\Users\fe\Desktop\smart_glasses and run:   python make_radxa_package.py
import os, sys, json, shutil, hashlib, random
from pathlib import Path
import yaml

ROOT      = Path(os.environ.get("SG_ROOT", r"C:\Users\fe\Desktop\smart_glasses"))
APP       = ROOT / "app_package"
DATA_YAML = ROOT / "data_smartglasses.yaml"
OUT       = ROOT / "SmartGlasses_Radxa_Package"
N_CALIB, N_TEST_IMAGES, VERSION = 200, 6, "v1"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ------------------------------------------------------------------ checks
need = [APP / "smartglasses_yolov8n_640.onnx", APP / "radxa_zero_3w" / "smartglasses_yolov8n_640.onnx",
        APP / "radxa_zero_3w" / "smartglasses_yolov8n_416.onnx", DATA_YAML]
missing = [str(p) for p in need if not p.exists()]
if missing:
    sys.exit("Missing required files:\n  " + "\n  ".join(missing) + "\nRun the notebook export cell first.")

cfg_data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
names = cfg_data["names"]
CLASSES = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
NC = len(CLASSES)

if OUT.exists():
    shutil.rmtree(OUT)
for d in ["models/onnx", "models/ncnn", "models/rknn", "models/source", "config", "board", "convert_rknn", "test_images"]:
    (OUT / d).mkdir(parents=True)
warnings = []

# ------------------------------------------------------------------ models
for s in (640, 416):
    shutil.copy2(APP / "radxa_zero_3w" / f"smartglasses_yolov8n_{s}.onnx", OUT / "models/onnx" / f"smartglasses_yolov8n_{s}.onnx")
    src = APP / "radxa_zero_3w" / f"ncnn_{s}"
    if src.exists():
        dst = OUT / "models/ncnn" / f"ncnn_{s}"
        shutil.copytree(src, dst)
        shutil.rmtree(dst / "__pycache__", ignore_errors=True)
        (dst / "model_ncnn.py").unlink(missing_ok=True)
    else:
        warnings.append(f"NCNN {s} folder not found (skipped)")
pt = APP / "smartglasses_yolov8n_640.pt"
if pt.exists():
    shutil.copy2(pt, OUT / "models/source" / pt.name)

# any .rknn files already built (search only likely folders, not the big venv)
found_rknn = []
for base in [APP, ROOT / "rknn_models", ROOT / "out_rknn", ROOT / "pack", ROOT / "rknn_pack"]:
    if base.exists():
        found_rknn += [p for p in base.rglob("*.rknn")]
for p in found_rknn:
    shutil.copy2(p, OUT / "models/rknn" / p.name)
if not found_rknn:
    (OUT / "models/rknn/PUT_RKNN_FILES_HERE.txt").write_text("Copy the .rknn files built on Linux into this folder (see README, Option B).\n", encoding="utf-8")
    warnings.append("No .rknn files found yet: the package works on CPU (ONNX/NCNN). Build the .rknn files on Linux, then drop them into models/rknn/")

# ------------------------------------------------------------------ config
CONFIG = {
    "model": "YOLOv8n fine-tuned, object detection", "version": VERSION,
    "target_board": "Radxa Zero 3W (RK3566, 2 GB)", "num_classes": NC, "classes": CLASSES,
    "input": {
        "available_sizes": [640, 416],
        "onnx": "NCHW float32 [1,3,S,S], RGB, values 0-1",
        "rknn": "NHWC uint8 [1,S,S,3], RGB 0-255 (the /255 scaling is baked into the .rknn)",
        "letterbox": {"keep_aspect_ratio": True, "pad_value": 0,
                      "note": "training images were letterboxed with BLACK edges, so pad with 0"},
    },
    "output": {
        "shape": f"[1, {4 + NC}, N] with N = 8400 (640 px) or 3549 (416 px)",
        "rows": "0-3: cx, cy, w, h in letterboxed pixels; 4+: per-class scores (already sigmoid, no objectness)",
        "decode": "transpose, class = argmax, score = max, apply per-class thresholds, xywh -> xyxy, class-aware NMS IoU 0.7, undo letterbox",
    },
    "thresholds": {
        "min_conf": 0.25, "default": 0.40,
        "per_class": {"downstairs": 0.25, "upstairs": 0.25, "pothole": 0.25, "car": 0.25, "truck": 0.25,
                      "bus": 0.25, "road_divider": 0.30, "person": 0.35},
        "ignore_classes": ["streetlight", "two_wheeler", "animal"],
        "danger_classes": ["downstairs", "upstairs", "pothole", "car", "truck", "bus"],
    },
    "spoken_names": {"zebracrossing": "zebra crossing", "road_divider": "road divider",
                     "downstairs": "stairs going down", "upstairs": "stairs going up"},
    "measured_on_dataset_splits": {"val_mAP50": 0.755, "val_mAP50_95": 0.561, "test_mAP50": 0.655, "test_mAP50_95": 0.451,
                                   "note": "not yet measured on the glasses camera"},
}
(OUT / "config/model_config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
(OUT / "config/labels.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
if (APP / "thresholds.json").exists():
    shutil.copy2(APP / "thresholds.json", OUT / "config/thresholds_calibrated.json")

# ------------------------------------------------------------------ board scripts
SETUP_SH = r'''#!/usr/bin/env bash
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
'''

TEST_PY = r'''# board/test_model.py - checks the model on still images (CPU ONNX or NPU RKNN) and saves annotated results.
# Usage:
#   python board/test_model.py --model models/onnx/smartglasses_yolov8n_640.onnx --image test_images
#   python board/test_model.py --model models/rknn/<file>.rknn --image test_images/some.jpg
import argparse, json, time
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent.parent
CFG = json.loads((HERE / "config" / "model_config.json").read_text(encoding="utf-8"))
NAMES = CFG["classes"]
TH = CFG["thresholds"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def letterbox(img_bgr, size, pad=0):
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img_bgr
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def nms(boxes, scores, cls, iou):
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    b = boxes + (cls[:, None] * 4096.0)                  # offset trick = class-aware NMS
    xywh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, iou)
    return np.array(idx, dtype=int).reshape(-1)


def decode(out, r, left, top, use_filters=True, iou=0.7):
    pred = np.asarray(out, dtype=np.float32)
    pred = pred.reshape(pred.shape[-2], pred.shape[-1]).T          # (N, 4+nc)
    scores = pred[:, 4:]
    cls = scores.argmax(1)
    conf = scores.max(1)
    thr = np.full(len(NAMES), TH["default"], dtype=np.float32)
    for i, n in enumerate(NAMES):
        if n in TH["per_class"]:
            thr[i] = TH["per_class"][n]
    keep = conf >= (thr[cls] if use_filters else TH["min_conf"])
    if use_filters:
        ignore = np.array([n in TH["ignore_classes"] for n in NAMES])
        keep &= ~ignore[cls]
    pred, cls, conf = pred[keep], cls[keep], conf[keep]
    if len(conf) == 0:
        return []
    xy, wh = pred[:, :2], pred[:, 2:4]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
    idx = nms(boxes, conf, cls, iou)
    boxes, conf, cls = boxes[idx], conf[idx], cls[idx]
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / r
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / r
    return [(NAMES[int(c)], float(s), b.tolist()) for b, s, c in zip(boxes, conf, cls)]


class OnnxBackend:
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        i = self.s.get_inputs()[0]
        self.name, self.size = i.name, int(i.shape[2])

    def __call__(self, rgb):
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        return self.s.run(None, {self.name: x})[0]


class RknnBackend:
    def __init__(self, path, size):
        from rknnlite.api import RKNNLite
        self.r = RKNNLite()
        assert self.r.load_rknn(str(path)) == 0, "load_rknn failed"
        assert self.r.init_runtime() == 0, "init_runtime failed (NPU driver / runtime version?)"
        self.size = size

    def __call__(self, rgb):
        return self.r.inference(inputs=[np.expand_dims(rgb, 0)], data_format=["nhwc"])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".onnx (CPU) or .rknn (NPU)")
    ap.add_argument("--image", required=True, help="image file or folder")
    ap.add_argument("--size", type=int, default=0, help="input size for .rknn (auto-detected from the file name: 416 or 640)")
    ap.add_argument("--all", action="store_true", help="show every detection >= 0.25 (no per-class filters)")
    ap.add_argument("--runs", type=int, default=10, help="timing repeats per image")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    mp = Path(a.model)
    if mp.suffix == ".rknn":
        size = a.size or (416 if "416" in mp.name else 640)
        model = RknnBackend(mp, size)
    else:
        model = OnnxBackend(mp)
    print(f"Model: {mp.name} | input {model.size}x{model.size}")

    p = Path(a.image)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    Path(a.out).mkdir(exist_ok=True)
    times = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print("cannot read", f); continue
        lb, r, left, top = letterbox(img, model.size)
        rgb = np.ascontiguousarray(lb[:, :, ::-1])
        model(rgb)                                                 # warm-up
        t0 = time.perf_counter()
        for _ in range(a.runs):
            out = model(rgb)
        ms = (time.perf_counter() - t0) / a.runs * 1000
        times.append(ms)
        dets = decode(out, r, left, top, use_filters=not a.all)
        print(f"\n{f.name}: {len(dets)} detections | {ms:.1f} ms/inference")
        for n, s, b in sorted(dets, key=lambda d: -d[1]):
            print(f"   {n:<14} {s:.2f}  box {[int(v) for v in b]}")
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{n} {s:.2f}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imwrite(str(Path(a.out) / f"result_{f.name}"), img)
    if times:
        print(f"\nAverage model time: {np.mean(times):.1f} ms/image (~{1000 / np.mean(times):.1f} FPS, model only)")
        print(f"Annotated images saved in: {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
'''

CONVERT_PY = r'''# Run on Linux x86_64 (PC / WSL / Colab), NOT on the board.
# Usage (from inside convert_rknn/):
#   python convert_to_rknn.py ../models/onnx/smartglasses_yolov8n_640.onnx smartglasses_yolov8n_640_int8.rknn int8
#   python convert_to_rknn.py ../models/onnx/smartglasses_yolov8n_640.onnx smartglasses_yolov8n_640_fp16.rknn fp16
import sys
from rknn.api import RKNN

onnx_path, out_path = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "int8"

rknn = RKNN(verbose=False)
# The model expects RGB scaled 0-1. The scaling is baked in here, so feed raw 0-255 RGB at runtime.
rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3566")
assert rknn.load_onnx(model=onnx_path) == 0, "load_onnx failed"
if mode == "int8":
    assert rknn.build(do_quantization=True, dataset="./dataset.txt") == 0, "int8 build failed"
else:
    assert rknn.build(do_quantization=False) == 0, "fp16 build failed"
assert rknn.export_rknn(out_path) == 0, "export failed"
rknn.release()
print("saved", out_path)
'''

(OUT / "board/setup_radxa.sh").write_text(SETUP_SH, encoding="utf-8", newline="\n")
(OUT / "board/test_model.py").write_text(TEST_PY, encoding="utf-8")
(OUT / "convert_rknn/convert_to_rknn.py").write_text(CONVERT_PY, encoding="utf-8")

# ------------------------------------------------------------------ calibration + test images
random.seed(0)
def pick(split_key, n):
    if split_key not in cfg_data:
        return []
    d = Path(cfg_data["path"]) / cfg_data[split_key]
    fs = [f for f in d.iterdir() if f.suffix.lower() in IMG_EXT] if d.exists() else []
    return random.sample(fs, min(n, len(fs)))

calib = pick("train", N_CALIB)
(OUT / "convert_rknn/calib").mkdir()
for f in calib:
    shutil.copy2(f, OUT / "convert_rknn/calib" / f.name)
(OUT / "convert_rknn/dataset.txt").write_text("\n".join(f"./calib/{f.name}" for f in calib) + "\n", encoding="utf-8")
if not calib:
    warnings.append("No calibration images copied (check the 'path'/'train' entries in data_smartglasses.yaml)")
for f in pick("val", N_TEST_IMAGES):
    shutil.copy2(f, OUT / "test_images" / f.name)

# ------------------------------------------------------------------ README
README = r'''# SmartGlasses YOLOv8n: Radxa Zero 3W install package (__VERSION__)

Object detector for the smart-glasses project (walking hazards and obstacles).
Board: **Radxa Zero 3W, RK3566, 2 GB RAM**. This package lets you put the model on the board and check that it works.

## What is inside
```
models/onnx/     smartglasses_yolov8n_640.onnx, _416.onnx   (CPU, works now)
models/ncnn/     ncnn_640/, ncnn_416/                       (CPU alternative, works now)
models/rknn/     .rknn files for the NPU                    (__RKNN_STATUS__)
models/source/   trained PyTorch weights (only needed to re-export)
config/          model_config.json (thresholds, preprocessing), labels.txt
board/           setup_radxa.sh, test_model.py              (run ON the board)
convert_rknn/    convert_to_rknn.py + 200 calibration images (run on a Linux x86 PC, NOT on the board)
test_images/     a few sample images for the check
MANIFEST.txt     file sizes + SHA-256 checksums
```

## About the model (please read)
- **__NC__ classes:** __CLASSES__
- **Measured on the dataset's own splits:** validation mAP50 0.755, test mAP50 0.655 (mAP50-95: 0.561 / 0.451).
  It has **not** been measured on the glasses camera yet. Real-world accuracy will probably be lower.
- **Reliable (AP50 about 0.8 or better):** footpath, chair, dustbin, table, zebracrossing, upstairs, downstairs, person, wall.
- **Middling:** pothole, road_divider, truck (they miss roughly 40-50% of cases).
- **Weak, use with care:** car and bus (inconsistent between splits).
- **Not usable (too few examples), ignored in config:** streetlight, two_wheeler, animal.
- It is an assistive aid, not a replacement for a cane or a guide.

## Option A: check it on the CPU (works today, no NPU)
1. Copy this folder to the board (USB stick, `scp`, or unzip it there). Open a terminal in it.
2. Install the dependencies (needs internet):
   ```
   bash board/setup_radxa.sh
   source ~/sg_env/bin/activate
   ```
3. Run the model on the sample images:
   ```
   python board/test_model.py --model models/onnx/smartglasses_yolov8n_640.onnx --image test_images
   python board/test_model.py --model models/onnx/smartglasses_yolov8n_416.onnx --image test_images
   ```
   It prints the detections and the time per image, and saves annotated pictures in `results/`.
4. **Please report back:** the "Average model time" line for both sizes, and whether the detections in `results/` look right.
   Speed on the CPU is expected to be slow; 416 should be clearly faster than 640. Both numbers are needed for the next decision.

## Option B: run on the NPU (INT8 `.rknn`)
The NPU needs `.rknn` files, which can only be built on a **Linux x86_64** machine (PC, WSL, Colab or Kaggle), not on the board and not on Windows.
1. On the Linux machine, with Python 3.10 to 3.12:
   ```
   pip install rknn-toolkit2
   cd convert_rknn
   python convert_to_rknn.py ../models/onnx/smartglasses_yolov8n_640.onnx smartglasses_yolov8n_640_int8.rknn int8
   python convert_to_rknn.py ../models/onnx/smartglasses_yolov8n_640.onnx smartglasses_yolov8n_640_fp16.rknn fp16
   ```
   (Repeat with the 416 file if wanted.) Build the **fp16** one too: it is the accuracy reference for the INT8 file.
2. Copy the `.rknn` files into `models/rknn/` on the board.
3. The board needs the NPU runtime `rknn-toolkit-lite2` and `librknnrt.so`. **Their version must match the `rknn-toolkit2` version used for the conversion**
   (see the Rockchip `rknn-toolkit2` repository on GitHub, folders `rknn-toolkit-lite2` and `rknpu2`). If `init_runtime` fails with a version message, this is the usual cause.
4. Test:
   ```
   python board/test_model.py --model models/rknn/smartglasses_yolov8n_640_int8.rknn --image test_images
   python board/test_model.py --model models/rknn/smartglasses_yolov8n_640_fp16.rknn --image test_images
   ```
5. Compare INT8 against FP16 on the same images. If INT8 loses obvious detections (stairs, potholes, vehicles), tell the project owner:
   a different conversion route exists.
- `test_model.py` expects `.rknn` files made with `convert_to_rknn.py`. Folders made by the Ultralytics `format=rknn` export have a separate `tail.onnx` and need different decoding.

## Input and output contract (for whoever writes the app)
- Preprocess: keep aspect ratio, resize to 640 (or 416), pad the remainder with **black (0)**, convert BGR to RGB.
- ONNX: float32 `[1,3,S,S]`, values 0-1. RKNN: uint8 `[1,S,S,3]`, values 0-255 (the divide-by-255 is inside the model).
- Output: `[1, __OUTROWS__, N]`. Rows 0-3 = cx, cy, w, h in letterboxed pixels; rows 4+ = class scores. N = 8400 (640) or 3549 (416).
- Postprocess: per-class thresholds and the ignore list from `config/model_config.json`, class-aware NMS at IoU 0.7, then undo the letterbox.
  `board/test_model.py` contains a working reference implementation.

## Troubleshooting
- `pip` cannot find a package: check the internet connection; the board must reach pypi.org.
- Out of memory: close other programs. The model itself is small, but the board has only 2 GB.
- `.rknn` fails to load: version mismatch between `rknn-toolkit2` (PC) and `rknn-toolkit-lite2` / `librknnrt.so` (board), see Option B step 3.
- Wrong or missing detections: first run with `--all` to see everything above 0.25, then compare with the ONNX result on the same image.

Check files with `MANIFEST.txt` (SHA-256) if a copy looks damaged.
'''
README = (README.replace("__VERSION__", VERSION).replace("__NC__", str(NC)).replace("__CLASSES__", ", ".join(CLASSES))
          .replace("__OUTROWS__", str(4 + NC))
          .replace("__RKNN_STATUS__", "included" if found_rknn else "EMPTY: build them with Option B"))
(OUT / "README.md").write_text(README, encoding="utf-8")

# ------------------------------------------------------------------ manifest + zip
lines = []
for p in sorted(OUT.rglob("*")):
    if p.is_file() and "calib" not in p.parts and p.name != "MANIFEST.txt":
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.relative_to(OUT).as_posix()}  ({p.stat().st_size / 1e6:.2f} MB)")
lines.append(f"(plus {len(calib)} calibration images in convert_rknn/calib)")
(OUT / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

zip_path = shutil.make_archive(str(ROOT / "SmartGlasses_Radxa_Package"), "zip", ROOT, OUT.name)
print("\n".join(lines))
print("\nPackage folder:", OUT)
print("Zip to send    :", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
for w in warnings:
    print("WARNING:", w)