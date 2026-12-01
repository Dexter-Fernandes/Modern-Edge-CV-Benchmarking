"""Export Depth Anything V2 Small to ONNX and check parity vs PyTorch.

Checkpoint: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0),
the transformers port of the official DepthAnything/Depth-Anything-V2 Small weights.
Base/Large are CC-BY-NC and are NOT used.

Usage (repo root, `depth` extra installed):
  PYTHONPATH=src flock <heavy.lock> python scripts/export/depth_anything_v2.py \
      --out-dir models/artifacts/depth-anything-v2-small --images-dir data/nyuv2/images

Fixed input 1x3x518x518 (the model's native size, 37x37 patches of 14), plain resize to 518x518
(no aspect preservation), RGB/255 then ImageNet mean/std. Output: relative inverse depth
(disparity-like, larger = closer), shape 1x518x518.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForDepthEstimation

REPO = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
SIZE = 518
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path: Path) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    return ((img - MEAN) / STD).transpose(2, 0, 1)[None].copy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForDepthEstimation.from_pretrained(REPO, revision=REVISION).eval()
    onnx_path = args.out_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            torch.randn(1, 3, SIZE, SIZE),
            str(onnx_path),
            input_names=["pixel_values"],
            output_names=["predicted_depth"],
            opset_version=args.opset,
            dynamo=False,
        )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    images = sorted(args.images_dir.glob("*.png")) + sorted(args.images_dir.glob("*.jpg"))
    images = images[: args.count]
    assert len(images) == args.count, f"need {args.count} images in {args.images_dir}"
    rows = []
    for path in images:
        x = preprocess(path)
        with torch.no_grad():
            ref = model(pixel_values=torch.from_numpy(x)).predicted_depth.numpy()
        out = sess.run(None, {"pixel_values": x})[0]
        diff = np.abs(ref - out)
        rows.append(
            {
                "image": path.name,
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "ref_range": [float(ref.min()), float(ref.max())],
            }
        )

    io = lambda items: [  # noqa: E731
        {"name": i.name, "shape": i.shape, "type": i.type} for i in items
    ]
    report = {
        "model": "Depth Anything V2 Small",
        "checkpoint": f"https://huggingface.co/{REPO}",
        "revision": REVISION,
        "licence": "Apache-2.0 (Small only; Base/Large are CC-BY-NC)",
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "opset": args.opset,
        "params_millions": sum(q.numel() for q in model.parameters()) / 1e6,
        "artifact_bytes": onnx_path.stat().st_size
        + sum(f.stat().st_size for f in args.out_dir.glob("*.data")),
        "io": {"inputs": io(sess.get_inputs()), "outputs": io(sess.get_outputs())},
        "preprocess": f"RGB, plain resize to {SIZE}x{SIZE} (bicubic), /255, ImageNet mean/std, NCHW",
        "output_meaning": "relative inverse depth (larger = closer), not metric",
        "parity_images_dir": str(args.images_dir),
        "parity": {
            "n_images": len(rows),
            "max_abs_diff": max(r["max_abs_diff"] for r in rows),
            "mean_abs_diff": float(np.mean([r["mean_abs_diff"] for r in rows])),
            "note": "abs difference of raw predicted_depth, PyTorch fp32 vs ONNX Runtime CPU fp32",
        },
        "per_image": rows,
    }
    (args.out_dir / "parity.json").write_text(json.dumps(report, indent=2))
    g = report["parity"]
    (args.out_dir / "parity.md").write_text(
        f"# Depth Anything V2 Small ONNX parity\n\n"
        f"- images: first {g['n_images']} of `{args.images_dir}` (sorted by name)\n"
        f"- checkpoint: {report['checkpoint']} @ {REVISION[:10]}; licence {report['licence']}\n"
        f"- params: {report['params_millions']:.3f} M; artifact bytes: {report['artifact_bytes']}\n"
        f"- I/O: {report['io']}\n\n"
        f"| metric | value |\n| --- | --- |\n"
        f"| max abs diff (predicted depth) | {g['max_abs_diff']:.6g} |\n"
        f"| mean abs diff (mean over images) | {g['mean_abs_diff']:.6g} |\n"
    )
    print(json.dumps({k: report[k] for k in ("params_millions", "artifact_bytes", "io", "parity")}, indent=2))


if __name__ == "__main__":
    main()
