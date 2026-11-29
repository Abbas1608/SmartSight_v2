# reference/test_model.py - reference pre/post-processing and a test runner for ONNX or TFLite models.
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
