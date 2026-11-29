# reference/check_tflite.py - inspects every .tflite in models/tflite, compares it with the ONNX model on the test images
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
