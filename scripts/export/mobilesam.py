"""Export MobileSAM (official ChaoningZhang/MobileSAM) to ONNX and check parity vs PyTorch.

Usage (from repo root; needs the `sam` extra and a MobileSAM checkout with weights/mobile_sam.pt):
  git clone --depth 1 https://github.com/ChaoningZhang/MobileSAM.git .tmp/MobileSAM
  PYTHONPATH=src flock <heavy.lock> python scripts/export/mobilesam.py \
      --repo .tmp/MobileSAM --out-dir models/artifacts/mobilesam \
      --coco-dir data/coco

Writes encoder.onnx, decoder.onnx, parity.json, parity.md into --out-dir.
Prompt: one box = two corner points (labels 2, 3), single mask (token 0, i.e.
multimask_output=False), no mask input.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from edgecvbench.sam_prompts import (
    BOXES_PER_IMAGE,
    IMAGES,
    MIN_BOX_SIDE,
    box_to_onnx_prompt,
    mask_iou,
    select_prompts,
    xywh_to_xyxy,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=Path(".tmp/MobileSAM"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--coco-dir", type=Path, required=True)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from mobile_sam import SamPredictor, sam_model_registry
    from mobile_sam.utils.onnx import SamOnnxModel

    class SingleMaskOnnx(SamOnnxModel):
        # multimask_output=False in SamPredictor == mask token 0
        def select_masks(self, masks, iou_preds, num_points):
            return masks[:, :1], iou_preds[:, :1]

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ckpt = str(args.repo / "weights/mobile_sam.pt")
    sam = sam_model_registry["vit_t"](checkpoint=ckpt).eval()

    # --- export ---
    enc_path, dec_path = out / "encoder.onnx", out / "decoder.onnx"
    size = sam.image_encoder.img_size
    with torch.no_grad():
        torch.onnx.export(
            sam.image_encoder,
            torch.randn(1, 3, size, size),
            str(enc_path),
            input_names=["input_image"],
            output_names=["image_embeddings"],
            opset_version=args.opset,
            dynamo=False,
        )
        emb = sam.prompt_encoder.image_embedding_size
        dec = SingleMaskOnnx(sam, return_single_mask=True)
        dummy = {
            "image_embeddings": torch.randn(1, 256, *emb),
            "point_coords": torch.randint(0, size, (1, 2, 2), dtype=torch.float),
            "point_labels": torch.tensor([[2, 3]], dtype=torch.float),
            "mask_input": torch.zeros(1, 1, 4 * emb[0], 4 * emb[1]),
            "has_mask_input": torch.zeros(1),
            "orig_im_size": torch.tensor([480, 640], dtype=torch.float),
        }
        torch.onnx.export(
            dec,
            tuple(dummy.values()),
            str(dec_path),
            input_names=list(dummy),
            output_names=["masks", "iou_predictions", "low_res_masks"],
            dynamic_axes={"point_coords": {1: "num_points"}, "point_labels": {1: "num_points"}},
            opset_version=args.opset,
            dynamo=False,
        )

    enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dsn = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

    # --- parity ---
    # Fresh reference model: tracing for export leaves TinyViT's cached attention state
    # different from a pristine load (embedding diffs of ~0.5 vs 3e-6), so don't reuse `sam`.
    sam = sam_model_registry["vit_t"](checkpoint=ckpt).eval()
    predictor = SamPredictor(sam)
    ann_file = args.coco_dir / "annotations/instances_val2017.json"
    coco = json.loads(ann_file.read_text())
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    selection = select_prompts(coco["annotations"])
    d_emb, d_mask, d_low, d_iou, ious, flips = [], [], [], [], [], []
    rows = []
    per_image = {}
    for image_id, anns in selection:
        img = np.array(Image.open(args.coco_dir / "val2017" / files[image_id]).convert("RGB"))
        captured = []
        hook = sam.image_encoder.register_forward_pre_hook(lambda _m, a: captured.append(a[0]))
        predictor.set_image(img)  # PyTorch: resize + normalize + pad + encoder
        hook.remove()
        x = captured[0]  # exactly the tensor the PyTorch encoder saw
        emb_o = enc.run(None, {"input_image": x.numpy()})[0]
        d_emb.append(float(np.abs(emb_o - predictor.features.numpy()).max()))
        per_image[image_id] = {"hw": list(img.shape[:2]), "embedding_max_abs_diff": d_emb[-1]}
        for a in anns:
            box = xywh_to_xyxy(a["bbox"])
            m_t, iou_t, low_t = predictor.predict(
                box=box, multimask_output=False, return_logits=True
            )
            coords, labels = box_to_onnx_prompt(box, img.shape[:2])
            m_o, iou_o, low_o = dsn.run(
                None,
                {
                    "image_embeddings": emb_o,  # ONNX encoder -> ONNX decoder (full pipeline)
                    "point_coords": coords,
                    "point_labels": labels,
                    "mask_input": np.zeros((1, 1, 256, 256), np.float32),
                    "has_mask_input": np.zeros(1, np.float32),
                    "orig_im_size": np.array(img.shape[:2], np.float32),
                },
            )
            thr = sam.mask_threshold
            miou = mask_iou(m_t[0] > thr, m_o[0, 0] > thr)
            d_mask.append(float(np.abs(m_t[0] - m_o[0, 0]).max()))
            d_low.append(float(np.abs(low_t[0] - low_o[0, 0]).max()))
            d_iou.append(float(np.abs(iou_t[0] - iou_o[0, 0])))
            ious.append(miou)
            rows.append({"image_id": image_id, "ann_id": a["id"], "box_xyxy": box.tolist(), "mask_iou": miou})

    params = lambda m: sum(q.numel() for q in m.parameters()) / 1e6  # noqa: E731
    io = lambda s: {  # noqa: E731
        "inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in s.get_inputs()],
        "outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in s.get_outputs()],
    }
    report = {
        "model": "MobileSAM (vit_t)",
        "repo": "https://github.com/ChaoningZhang/MobileSAM",
        "repo_commit": subprocess.check_output(
            ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "licence": "Apache-2.0",
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "opset": args.opset,
        "params_millions": {
            "total": params(sam),
            "image_encoder": params(sam.image_encoder),
            "prompt_encoder": params(sam.prompt_encoder),
            "mask_decoder": params(sam.mask_decoder),
        },
        "artifact_bytes": {"encoder": enc_path.stat().st_size, "decoder": dec_path.stat().st_size},
        "graphs": {"encoder": io(enc), "decoder": io(dsn)},
        "prompt": "box -> 2 corner points, labels 2 (top-left) and 3 (bottom-right), scaled so "
        "longest side = 1024; single mask (token 0 = multimask_output=False); no mask input "
        "(has_mask_input=0). Encoder input is the preprocessed tensor: resize longest side to "
        "1024, (x - mean)/std with mean [123.675,116.28,103.53], std [58.395,57.12,57.375], "
        "zero-pad bottom/right to 1024x1024.",
        "selection_rule": f"image ids: ascending ids in val2017 instances with >=1 qualifying "
        f"annotation, first {IMAGES}; boxes: per image first {BOXES_PER_IMAGE} qualifying "
        f"annotations by ascending annotation id. Qualifying: iscrowd=0, bbox w>={MIN_BOX_SIDE} "
        f"and h>={MIN_BOX_SIDE}.",
        "image_ids": [i for i, _ in selection],
        "n_images": len(selection),
        "n_prompts": len(rows),
        "parity": {
            "note": "PyTorch = SamPredictor.predict(box, multimask_output=False, return_logits=True); "
            "ONNX = encoder.onnx -> decoder.onnx, CPUExecutionProvider. Masks are logits at "
            "original image size; binarized at 0.0.",
            "max_abs_diff_encoder_embeddings": max(d_emb),
            "max_abs_diff_mask_logits": max(d_mask),
            "max_abs_diff_low_res_logits": max(d_low),
            "max_abs_diff_iou_predictions": max(d_iou),
            "mask_agreement_iou_mean": float(np.mean(ious)),
            "mask_agreement_iou_min": float(np.min(ious)),
        },
        "per_image": per_image,
        "prompts": rows,
    }
    (out / "parity.json").write_text(json.dumps(report, indent=2))
    g = report["parity"]
    (out / "parity.md").write_text(
        f"# MobileSAM ONNX parity\n\n"
        f"- {report['n_images']} val2017 images, {report['n_prompts']} GT box prompts\n"
        f"- selection: {report['selection_rule']}\n"
        f"- image ids: {report['image_ids']}\n"
        f"- licence: {report['licence']} ({report['repo']} @ {report['repo_commit'][:10]})\n"
        f"- params (M): {report['params_millions']}\n"
        f"- artifact bytes: {report['artifact_bytes']}\n\n"
        f"| metric | value |\n| --- | --- |\n"
        + "".join(f"| {k} | {v:.6g} |\n" for k, v in g.items() if isinstance(v, float))
        + "\nGraph I/O and prompt format: see parity.json.\n"
    )
    print(json.dumps({k: report[k] for k in ("params_millions", "artifact_bytes", "parity")}, indent=2))


if __name__ == "__main__":
    main()
