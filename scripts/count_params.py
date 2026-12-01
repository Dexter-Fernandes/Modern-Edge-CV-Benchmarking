"""Write models/params.json: {model_id: {"params_m": float, "method": str}} (millions of parameters).

Single source of truth for the `params_m` result/report column and the model manifest.
Methods:
  ultralytics  load .pt, model.fuse() (inference graph: BN folded, end2end one2many head dropped
               where Ultralytics does so), sum p.numel() over parameters()
  parity.json  value recorded by the E1a/E2a/E3a export scripts (PyTorch count), not recounted
  safetensors  sum of float tensors in the HF checkpoint header (no download of weights);
               includes the text encoder; excludes int64 buffers
Usage: python scripts/count_params.py --models-dir models
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import urllib.request
from pathlib import Path


def ultralytics_params_m(path: Path) -> float:
    from ultralytics import RTDETR, YOLO

    model = (RTDETR if path.name.startswith("rtdetr") else YOLO)(str(path)).model
    model.fuse()
    return sum(p.numel() for p in model.parameters()) / 1e6


def safetensors_params_m(repo: str) -> float:
    url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"

    def get(a: int, b: int) -> bytes:
        return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"}), timeout=60).read()

    size = struct.unpack("<Q", get(0, 7))[0]
    header = json.loads(get(8, 7 + size))
    return sum(math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__" and v["dtype"] == "F32") / 1e6


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default="models")
    root = Path(parser.parse_args().models_dir)
    out: dict[str, dict] = {}
    for mid in ["yolov8n", "yolov10n", "yolo26n", "rtdetr-l", "yolov8m"]:
        out[mid] = {"params_m": round(ultralytics_params_m(root / "weights" / f"{mid}.pt"), 6), "method": "ultralytics fused, torch numel"}
    for mid in ["mobilesam", "efficientvit-sam-l0", "depth-anything-v2-small"]:
        total = json.loads((root / "artifacts" / mid / "parity.json").read_text())["params_millions"]
        out[mid] = {"params_m": total["total"] if isinstance(total, dict) else total, "method": "parity.json (torch numel)"}
    out["grounding-dino-tiny"] = {
        "params_m": round(safetensors_params_m("IDEA-Research/grounding-dino-tiny"), 6),
        "method": "HF safetensors header, float tensors, includes text encoder",
    }
    (root / "params.json").write_text(json.dumps(out, indent=2) + "\n")
    for mid, v in out.items():
        print(f"{mid}\t{v['params_m']}\t{v['method']}")


if __name__ == "__main__":
    main()
