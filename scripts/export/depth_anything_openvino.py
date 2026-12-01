"""Convert the Depth Anything V2 Small ONNX to an OpenVINO IR (FP32): <model-dir>/openvino/model.xml.

Usage: python scripts/export/depth_anything_openvino.py models/artifacts/depth-anything-v2-small
"""

import sys
from pathlib import Path

import openvino as ov

model_dir = Path(sys.argv[1])
ov.save_model(ov.convert_model(model_dir / "model.onnx"), model_dir / "openvino" / "model.xml", compress_to_fp16=False)
