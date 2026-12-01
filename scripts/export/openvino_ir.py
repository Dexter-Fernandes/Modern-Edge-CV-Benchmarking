"""Convert an ONNX file to an OpenVINO IR (FP32): <out-dir>/<onnx stem>.xml.

Used on the pod for Grounding DINO (the SAM models read ONNX directly; Depth Anything has its own
depth_anything_openvino.py). The IR keeps FP32 weights: the adapter pins the inference precision to f32.

Usage: python scripts/export/openvino_ir.py --onnx models/artifacts/grounding-dino-tiny/grounding_dino_tiny_800.onnx
"""

import argparse
from pathlib import Path


def ir_path(onnx: Path, out_dir: Path | None = None) -> Path:
    """Default location: an `openvino/` directory next to the ONNX file."""
    return (out_dir or onnx.parent / "openvino") / f"{onnx.stem}.xml"


def convert(onnx: Path, out_dir: Path | None = None, force: bool = False) -> Path:
    target = ir_path(onnx, out_dir)
    if target.exists() and not force:
        print(f"IR exists, skipping: {target}")
        return target
    import openvino as ov

    target.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov.convert_model(onnx), target, compress_to_fp16=False)
    print(f"Wrote {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    convert(args.onnx, args.out_dir, args.force)
