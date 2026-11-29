# board/test_model.py - checks the model on still images (CPU ONNX or NPU RKNN) and saves annotated results.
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
