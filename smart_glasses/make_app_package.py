# make_app_package.py
# Builds SmartGlasses_App_Package/ (+ .zip) for the mobile-app side: ONNX + TFLite (LiteRT) + contract + reference code.
# Put this file in C:\Users\fe\Desktop\smart_glasses and run:   python make_app_package.py
# Re-run it after you add the .tflite files (it picks them up from out_litert\, litert_models\ or app_package\).
import os, sys, json, shutil, hashlib, random
from pathlib import Path
import yaml

ROOT      = Path(os.environ.get("SG_ROOT", r"C:\Users\fe\Desktop\smart_glasses"))
APP       = ROOT / "app_package"
DATA_YAML = ROOT / "data_smartglasses.yaml"
OUT       = ROOT / "SmartGlasses_App_Package"
N_TEST_IMAGES, VERSION = 8, "v1"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

need = [APP / "smartglasses_yolov8n_640.onnx", DATA_YAML]
missing = [str(p) for p in need if not p.exists()]
if missing:
    sys.exit("Missing required files:\n  " + "\n  ".join(missing) + "\nRun the notebook export cell first.")

cfg_data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
names = cfg_data["names"]
CLASSES = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
NC = len(CLASSES)

if OUT.exists():
    shutil.rmtree(OUT)
for d in ["models/onnx", "models/tflite", "models/source", "config", "reference", "export_tflite", "test_images"]:
    (OUT / d).mkdir(parents=True)
warnings = []

# ------------------------------------------------------------------ models
shutil.copy2(APP / "smartglasses_yolov8n_640.onnx", OUT / "models/onnx/smartglasses_yolov8n_640.onnx")
pt = APP / "smartglasses_yolov8n_640.pt"
if pt.exists():
    shutil.copy2(pt, OUT / "models/source" / pt.name)
else:
    warnings.append("smartglasses_yolov8n_640.pt not found in app_package (needed to build the .tflite on Linux)")

found_tflite = []
for base in [ROOT / "out_litert", ROOT / "litert_models", ROOT / "out", APP]:
    if base.exists():
        found_tflite += [p for p in base.rglob("*.tflite")]
seen = set()
for p in found_tflite:
    if p.name in seen:
        continue
    seen.add(p.name)
    shutil.copy2(p, OUT / "models/tflite" / p.name)
if not seen:
    (OUT / "models/tflite/PUT_TFLITE_FILES_HERE.txt").write_text(
        "Build the .tflite files on Linux x86_64 (Colab/Kaggle/WSL) with export_tflite/export_litert.py and put them here.\n"
        "Then run check_tflite.py (see README, section 5).\n", encoding="utf-8")
    warnings.append("No .tflite files found yet: the package contains ONNX only. Build them on Linux, put them in out_litert\\ and re-run this script.")

# contract written by reference/check_tflite.py (copy it next to the .tflite files, e.g. into out_litert\)
for base in [ROOT / "out_litert", ROOT / "litert_models", ROOT / "out"]:
    c = base / "tflite_contract.json"
    if c.exists():
        shutil.copy2(c, OUT / "config/tflite_contract.json")
        break
else:
    if seen:
        warnings.append("No tflite_contract.json found: run reference/check_tflite.py on Linux and copy config/tflite_contract.json next to the .tflite files")

# ------------------------------------------------------------------ config
CONFIG = {
    "model": "YOLOv8n fine-tuned, object detection", "version": VERSION,
    "num_classes": NC, "classes": CLASSES,
    "input": {
        "size": 640,
        "onnx": "NCHW float32 [1,3,640,640], RGB, values 0-1",
        "tflite": "read from the .tflite file; run reference/check_tflite.py to write config/tflite_contract.json (recent Ultralytics LiteRT exports are NCHW float)",
        "letterbox": {"keep_aspect_ratio": True, "pad_value": 0,
                      "note": "training images were letterboxed with BLACK edges, so pad with 0. Feed the frame upright (apply camera rotation first)."},
    },
    "output": {
        "onnx_shape": f"[1, {4 + NC}, 8400]",
        "rows": "0-3: cx, cy, w, h in letterboxed 640-pixel units; 4+: per-class scores (already sigmoid, no objectness)",
        "tflite_note": "box units (pixels vs 0-1) must be verified with check_tflite.py; the reference decoder auto-detects it",
        "decode": "transpose, class = argmax, score = max, per-class thresholds, xywh -> xyxy, class-aware NMS IoU 0.7, undo letterbox",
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
    "alerts": {
        "zones": "image width split 25% / 50% / 25% into left / front / right by box centre x",
        "min_consecutive_frames": 3, "repeat_seconds": 6.0,
        "close_if_box_height_over_frame_fraction": 0.60,
        "max_phrases_per_announcement": 2,
        "priority": "danger classes first, then close objects, then larger boxes",
        "phrase": "[Close ]<spoken name> on the left | on the right | ahead",
        "note": "values taken from the laptop/phone-camera test script; tune them on real walking tests",
    },
    "measured_on_dataset_splits": {"val_mAP50": 0.755, "val_mAP50_95": 0.561, "test_mAP50": 0.655, "test_mAP50_95": 0.451,
                                   "note": "not yet measured on the glasses/phone camera"},
}
(OUT / "config/model_config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
(OUT / "config/labels.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
if (APP / "thresholds.json").exists():
    shutil.copy2(APP / "thresholds.json", OUT / "config/thresholds_calibrated.json")

# ------------------------------------------------------------------ reference code
TEST_PY = r'''# reference/test_model.py - reference pre/post-processing and a test runner for ONNX or TFLite models.
# Usage (from the package folder):
#   python reference/test_model.py --model models/onnx/smartglasses_yolov8n_640.onnx --image test_images
#   python reference/test_model.py --model models/tflite/<file>.tflite --image test_images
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


def raw_to_pred(out):
    # accepts [1, 4+nc, N], [1, N, 4+nc] or 2-D versions; returns (N, 4+nc)
    a = np.asarray(out, dtype=np.float32)
    a = a.reshape(-1, a.shape[-1]) if a.ndim > 2 else a
    if a.shape[0] == 4 + len(NAMES):
        return a.T
    if a.shape[1] == 4 + len(NAMES):
        return a
    raise ValueError(f"unexpected output shape {a.shape}, expected a dimension of {4 + len(NAMES)}")


def boxes_are_normalized(pred):
    return float(np.abs(pred[:, :4]).max()) <= 2.0


def decode(out, size, r, left, top, use_filters=True, iou=0.7):
    pred = raw_to_pred(out).copy()
    if boxes_are_normalized(pred):
        pred[:, :4] *= size                                    # TFLite exports may give 0-1 boxes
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
        self.info = {"backend": "onnx", "input_shape": list(i.shape), "layout": "NCHW", "dtype": "float32"}

    def __call__(self, rgb):
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        return self.s.run(None, {self.name: x})[0]


class TfliteBackend:
    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            try:
                from tflite_runtime.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf
                Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=str(path))
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        shape = [int(v) for v in self.inp["shape"]]
        if shape[-1] == 3:
            self.nchw, self.size = False, shape[1]
        elif shape[1] == 3:
            self.nchw, self.size = True, shape[2]
        else:
            raise ValueError(f"cannot work out the input layout from shape {shape}")
        self.info = {"backend": "tflite", "input_shape": shape, "layout": "NCHW" if self.nchw else "NHWC",
                     "dtype": np.dtype(self.inp["dtype"]).name,
                     "output_shapes": [[int(v) for v in o["shape"]] for o in self.it.get_output_details()]}

    def __call__(self, rgb):
        x = rgb.astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None] if self.nchw else x[None]
        dt = self.inp["dtype"]
        if dt != np.float32:
            scale, zp = self.inp["quantization"]
            x = np.clip(np.round(x / scale + zp), np.iinfo(dt).min, np.iinfo(dt).max).astype(dt)
        self.it.set_tensor(self.inp["index"], np.ascontiguousarray(x))
        self.it.invoke()
        best = None
        for o in self.it.get_output_details():
            t = self.it.get_tensor(o["index"])
            if o["dtype"] != np.float32:
                s, z = o["quantization"]
                t = (t.astype(np.float32) - z) * s
            if best is None or t.size > best.size:
                best = t
        return best


def load_backend(path):
    path = Path(path)
    return TfliteBackend(path) if path.suffix == ".tflite" else OnnxBackend(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".onnx or .tflite")
    ap.add_argument("--image", required=True, help="image file or folder")
    ap.add_argument("--all", action="store_true", help="show every detection >= 0.25 (no per-class filters)")
    ap.add_argument("--runs", type=int, default=10, help="timing repeats per image")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    model = load_backend(a.model)
    print(f"Model: {Path(a.model).name} | {model.info}")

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
        dets = decode(out, model.size, r, left, top, use_filters=not a.all)
        print(f"\n{f.name}: {len(dets)} detections | {ms:.1f} ms/inference (this computer)")
        for n, s, b in sorted(dets, key=lambda d: -d[1]):
            print(f"   {n:<14} {s:.2f}  box {[int(v) for v in b]}")
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{n} {s:.2f}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imwrite(str(Path(a.out) / f"result_{f.name}"), img)
    if times:
        print(f"\nAverage: {np.mean(times):.1f} ms/image on this computer (not the phone)")
        print(f"Annotated images saved in: {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''# reference/check_tflite.py - inspects every .tflite in models/tflite, compares it with the ONNX model on the test images
# and writes config/tflite_contract.json (input layout, output shape, box units, agreement with ONNX).
# Run on Linux/Colab/Kaggle (or any machine where ai-edge-litert or tensorflow works):
#   pip install ai-edge-litert onnxruntime opencv-python-headless numpy
#   python reference/check_tflite.py
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_model as T

ROOT = T.HERE


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(ROOT / "models/onnx/smartglasses_yolov8n_640.onnx"))
    ap.add_argument("--images", default=str(ROOT / "test_images"))
    a = ap.parse_args()

    files = sorted((ROOT / "models/tflite").glob("*.tflite"))
    if not files:
        sys.exit("No .tflite files in models/tflite/. Build them first (README, section 5).")
    imgs = sorted(f for f in Path(a.images).iterdir() if f.suffix.lower() in T.IMG_EXT)
    onnx = T.OnnxBackend(a.onnx)
    contract = {}

    for tf_path in files:
        tb = T.TfliteBackend(tf_path)
        print(f"\n=== {tf_path.name}\n{tb.info}")
        ref_total = matched = tfl_total = 0
        normalized = []
        for f in imgs:
            img = cv2.imread(str(f))
            lb, r, left, top = T.letterbox(img, tb.size)
            rgb = np.ascontiguousarray(lb[:, :, ::-1])
            out_t, out_o = tb(rgb), onnx(rgb)
            normalized.append(T.boxes_are_normalized(T.raw_to_pred(out_t)))
            dt = T.decode(out_t, tb.size, r, left, top, use_filters=False)
            do = T.decode(out_o, onnx.size, r, left, top, use_filters=False)
            ref_total += len(do); tfl_total += len(dt)
            used = set()
            for n, s, b in do:
                for j, (n2, s2, b2) in enumerate(dt):
                    if j not in used and n2 == n and iou(b, b2) > 0.9:
                        used.add(j); matched += 1; break
        pct = round(100 * matched / max(ref_total, 1), 2)
        print(f"ONNX detections {ref_total} | TFLite detections {tfl_total} | ONNX dets matched by TFLite: {matched} = {pct}%")
        print("boxes normalised (0-1):", all(normalized))
        contract[tf_path.name] = {**tb.info, "boxes_normalized_0_1": bool(all(normalized)),
                                  "images_checked": len(imgs), "onnx_dets_matched_pct": pct,
                                  "note": "fp32 should match ONNX closely (>= 98%); dynamic/INT8 variants may be lower"}
    (ROOT / "config/tflite_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print("\nWrote config/tflite_contract.json")


if __name__ == "__main__":
    main()
'''

EXPORT_PY = r'''# export_tflite/export_litert.py - builds the .tflite (LiteRT) files. Needs LINUX x86_64 (Colab / Kaggle / WSL).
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
'''

(OUT / "reference/test_model.py").write_text(TEST_PY, encoding="utf-8")
(OUT / "reference/check_tflite.py").write_text(CHECK_PY, encoding="utf-8")
(OUT / "export_tflite/export_litert.py").write_text(EXPORT_PY, encoding="utf-8")

random.seed(0)
if "val" in cfg_data:
    d = Path(cfg_data["path"]) / cfg_data["val"]
    fs = [f for f in d.iterdir() if f.suffix.lower() in IMG_EXT] if d.exists() else []
    for f in random.sample(fs, min(N_TEST_IMAGES, len(fs))):
        shutil.copy2(f, OUT / "test_images" / f.name)
if not any((OUT / "test_images").iterdir()):
    warnings.append("No test images copied (check the 'path'/'val' entries in data_smartglasses.yaml)")

# ------------------------------------------------------------------ README
README = r'''# SmartGlasses YOLOv8n: app package (__VERSION__)

Object detector for the smart-glasses assistant (walking hazards and obstacles). This package is for building the **phone app**.

## 1. What is inside
```
models/onnx/       smartglasses_yolov8n_640.onnx       (works now)
models/tflite/     .tflite (LiteRT) files               (__TFLITE_STATUS__)
models/source/     trained PyTorch weights (needed only to re-export)
config/            model_config.json (thresholds, preprocessing, alert rules), labels.txt
reference/         test_model.py (reference pre/post-processing), check_tflite.py
export_tflite/     export_litert.py (builds the .tflite on Linux)
test_images/       sample images
MANIFEST.txt       file sizes + SHA-256 checksums
```

## 2. About the model (please read)
- **__NC__ classes:** __CLASSES__
- **Measured on the dataset's own splits:** validation mAP50 0.755, test mAP50 0.655 (mAP50-95: 0.561 / 0.451).
  It has **not** been measured on the phone/glasses camera. Expect lower accuracy in the real world.
- **Reliable (AP50 about 0.8 or better):** footpath, chair, dustbin, table, zebracrossing, upstairs, downstairs, person, wall.
- **Middling (they miss roughly 40-50%):** pothole, road_divider, truck. **Weak:** car, bus.
- **Not usable (too few examples), ignored in the config:** streetlight, two_wheeler, animal.
- It is an assistive aid, not a replacement for a cane or a guide.

## 3. Which file to use
- **`.tflite` (fp32):** the main file for an Android app. A phone GPU delegate runs it in half precision automatically.
- **`.tflite` (w8a32):** smaller file (int8 weights, float activations), no calibration needed. Compare its accuracy with fp32 before choosing it.
- **`.onnx`:** works with ONNX Runtime packages and is the reference for checking the TFLite files.
- Measure speed on the target phone. The numbers on a PC mean nothing for the phone.

## 4. Input / output contract (ONNX)
- Preprocess: take the **upright** camera frame (apply the sensor rotation first), keep the aspect ratio, resize to 640 on the long side,
  pad the rest with **black (0)** to 640x640, BGR to RGB, divide by 255.
- Input: float32 `[1,3,640,640]` (NCHW). Output: `[1, __OUTROWS__, 8400]`: rows 0-3 = cx, cy, w, h in 640-pixel letterbox units, rows 4+ = class scores.
- Postprocess: transpose to 8400 x __OUTROWS__, class = argmax, score = max, apply the per-class thresholds and ignore list from `config/model_config.json`,
  class-aware NMS at IoU 0.7, then undo the letterbox (subtract the padding, divide by the scale).
- **TFLite:** the exported `.tflite` can differ (layout and box units). Do not assume. Run `reference/check_tflite.py`; it writes `config/tflite_contract.json`
  with the real input shape, layout, output shape and whether boxes are 0-1 or pixels. The reference decoder handles both.
- `reference/test_model.py` is a working reference implementation of all of the above (Python, ONNX and TFLite).

## 5. Build the .tflite files (needs Linux x86_64: Colab, Kaggle or WSL; not Windows)
```
pip install ultralytics
python export_tflite/export_litert.py models/source/smartglasses_yolov8n_640.pt models/tflite
pip install ai-edge-litert onnxruntime opencv-python-headless numpy
python reference/check_tflite.py
```
Copy the resulting `.tflite` files **and** `config/tflite_contract.json` back to the project owner. Expect `[ok]` for fp32 and w8a32. In `check_tflite.py`, the fp32 file should agree with the ONNX model on about 98% or more of the detections.
If it is clearly lower, do not ship the file; report the printed numbers.

## 6. Quick test on a PC
```
pip install onnxruntime opencv-python-headless numpy
python reference/test_model.py --model models/onnx/smartglasses_yolov8n_640.onnx --image test_images
```
It prints detections and saves annotated images in `results/`. Add `--all` to see every detection above 0.25.

## 7. Alert logic that was tested on a laptop/phone camera (see `alerts` in the config)
- Split the frame width 25% / 50% / 25% into left / front / right using the box centre.
- Announce a detection only after it has appeared in 3 frames in a row, and do not repeat the same object and side within 6 seconds.
- Call it "close" when the box height is more than 60% of the frame height (a rough heuristic, not a distance).
- Speak danger classes first (stairs, pothole, vehicles); at most 2 phrases at a time; newest message replaces a pending one.

## 8. Integration notes
- Flutter: options include a LiteRT/TFLite package, an ONNX Runtime package, or the official Ultralytics YOLO Flutter plugin.
  Check each package's current documentation for loading a custom model, input layout and output format before choosing.
- Camera frames are usually rotated by the sensor orientation. Wrong rotation is the most common cause of "the model sees nothing".
- Apply the thresholds per class, not one global value.
- Test on real walking footage from the actual camera and keep notes on misses and false alarms; that data is what improves the next version.

Check files with `MANIFEST.txt` (SHA-256) if a copy looks damaged.
'''
README = (README.replace("__VERSION__", VERSION).replace("__NC__", str(NC)).replace("__CLASSES__", ", ".join(CLASSES))
          .replace("__OUTROWS__", str(4 + NC))
          .replace("__TFLITE_STATUS__", "included" if seen else "EMPTY: build them with section 5"))
(OUT / "README.md").write_text(README, encoding="utf-8")

# ------------------------------------------------------------------ manifest + zip
lines = []
for p in sorted(OUT.rglob("*")):
    if p.is_file() and p.name != "MANIFEST.txt":
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.relative_to(OUT).as_posix()}  ({p.stat().st_size / 1e6:.2f} MB)")
(OUT / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

zip_path = shutil.make_archive(str(ROOT / "SmartGlasses_App_Package"), "zip", ROOT, OUT.name)
print("\n".join(lines))
print("\nPackage folder:", OUT)
print("Zip to send    :", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
for w in warnings:
    print("WARNING:", w)