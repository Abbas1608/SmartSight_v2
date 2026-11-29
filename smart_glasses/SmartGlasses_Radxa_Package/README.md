# SmartGlasses YOLOv8n: Radxa Zero 3W install package (v1)

Object detector for the smart-glasses project (walking hazards and obstacles).
Board: **Radxa Zero 3W, RK3566, 2 GB RAM**. This package lets you put the model on the board and check that it works.

## What is inside
```
models/onnx/     smartglasses_yolov8n_640.onnx, _416.onnx   (CPU, works now)
models/ncnn/     ncnn_640/, ncnn_416/                       (CPU alternative, works now)
models/rknn/     .rknn files for the NPU                    (EMPTY: build them with Option B)
models/source/   trained PyTorch weights (only needed to re-export)
config/          model_config.json (thresholds, preprocessing), labels.txt
board/           setup_radxa.sh, test_model.py              (run ON the board)
convert_rknn/    convert_to_rknn.py + 200 calibration images (run on a Linux x86 PC, NOT on the board)
test_images/     a few sample images for the check
MANIFEST.txt     file sizes + SHA-256 checksums
```

## About the model (please read)
- **17 classes:** animal, bus, car, chair, downstairs, dustbin, footpath, person, pothole, road_divider, streetlight, table, truck, two_wheeler, upstairs, wall, zebracrossing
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
- Output: `[1, 21, N]`. Rows 0-3 = cx, cy, w, h in letterboxed pixels; rows 4+ = class scores. N = 8400 (640) or 3549 (416).
- Postprocess: per-class thresholds and the ignore list from `config/model_config.json`, class-aware NMS at IoU 0.7, then undo the letterbox.
  `board/test_model.py` contains a working reference implementation.

## Troubleshooting
- `pip` cannot find a package: check the internet connection; the board must reach pypi.org.
- Out of memory: close other programs. The model itself is small, but the board has only 2 GB.
- `.rknn` fails to load: version mismatch between `rknn-toolkit2` (PC) and `rknn-toolkit-lite2` / `librknnrt.so` (board), see Option B step 3.
- Wrong or missing detections: first run with `--all` to see everything above 0.25, then compare with the ONNX result on the same image.

Check files with `MANIFEST.txt` (SHA-256) if a copy looks damaged.
