# SmartGlasses YOLOv8n: app package (v1)

Object detector for the smart-glasses assistant (walking hazards and obstacles). This package is for building the **phone app**.

## 1. What is inside
```
models/onnx/       smartglasses_yolov8n_640.onnx       (works now)
models/tflite/     .tflite (LiteRT) files               (EMPTY: build them with section 5)
models/source/     trained PyTorch weights (needed only to re-export)
config/            model_config.json (thresholds, preprocessing, alert rules), labels.txt
reference/         test_model.py (reference pre/post-processing), check_tflite.py
export_tflite/     export_litert.py (builds the .tflite on Linux)
test_images/       sample images
MANIFEST.txt       file sizes + SHA-256 checksums
```

## 2. About the model (please read)
- **17 classes:** animal, bus, car, chair, downstairs, dustbin, footpath, person, pothole, road_divider, streetlight, table, truck, two_wheeler, upstairs, wall, zebracrossing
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
- Input: float32 `[1,3,640,640]` (NCHW). Output: `[1, 21, 8400]`: rows 0-3 = cx, cy, w, h in 640-pixel letterbox units, rows 4+ = class scores.
- Postprocess: transpose to 8400 x 21, class = argmax, score = max, apply the per-class thresholds and ignore list from `config/model_config.json`,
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
