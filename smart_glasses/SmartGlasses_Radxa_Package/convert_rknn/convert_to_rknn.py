# Run on Linux x86_64 (PC / WSL / Colab), NOT on the board.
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
