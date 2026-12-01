"""Export MIT HAN Lab EfficientViT-SAM-L0 to ONNX and check parity vs PyTorch.

Usage (from repo root; needs the `esam` extra, plus onnxsim/triton are stubbed here):
  git clone --depth 1 https://github.com/mit-han-lab/efficientvit.git .tmp/efficientvit
  curl -L -o .tmp/ckpt/efficientvit_sam_l0.pt \
      https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt
  PYTHONPATH=src flock <heavy.lock> python scripts/export/efficientvit_sam.py \
      --repo .tmp/efficientvit --checkpoint .tmp/ckpt/efficientvit_sam_l0.pt \
      --out-dir models/artifacts/efficientvit-sam-l0 --coco-dir data/coco

Writes encoder.onnx, decoder.onnx, parity.json, parity.md into --out-dir.
Prompt: one box = two corner points (labels 2, 3), single mask (mask token 0, i.e.
multimask_output=False), no mask input. The decoder graph ends at the 256x256 low-res
logits (upstream design); upsample/crop/resize to the original size is torch code applied
identically to both sides in the parity check.
Same 20 images x boxes rule as scripts/export/mobilesam.py (E1a).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

MIN_BOX_SIDE, IMAGES, BOXES_PER_IMAGE = 32, 20, 3  # keep identical to E1a's sam_prompts.py


def select_prompts(annotations, n_images=IMAGES, per_image=BOXES_PER_IMAGE):
    """Ascending image ids with a qualifying annotation; per image the first `per_image`
    qualifying annotations by ascending id (iscrowd=0, bbox w,h >= MIN_BOX_SIDE)."""
    by_image: dict[int, list[dict]] = {}
    for ann in sorted(annotations, key=lambda a: a["id"]):
        _, _, w, h = ann["bbox"]
        if ann.get("iscrowd", 0) == 0 and w >= MIN_BOX_SIDE and h >= MIN_BOX_SIDE:
            by_image.setdefault(ann["image_id"], []).append(ann)
    return [(i, by_image[i][:per_image]) for i in sorted(by_image)[:n_images]]


def mask_iou(a, b) -> float:
    import numpy as np

    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=Path(".tmp/efficientvit"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--coco-dir", type=Path, required=True)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    import numpy as np
    import onnxruntime as ort
    import torch
    from PIL import Image

    # upstream imports onnxsim (export helper) and triton (GPU norm kernel) at import time; unused here
    import torchvision.models  # noqa: F401  load torch internals before triton is faked
    import torch._inductor.utils  # noqa: F401

    stubs = ("onnxsim", "triton", "triton.language")
    for name in stubs:
        sys.modules[name] = mock.MagicMock()
    sys.path.insert(0, str(args.repo.resolve()))
    sys.path.insert(0, str((args.repo / "applications/efficientvit_sam").resolve()))
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    from deployment.onnx.export_decoder import DecoderOnnxModel
    from deployment.onnx.export_encoder import EncoderOnnxModel

    for name in stubs:  # torch.onnx imports the real triton lazily; drop the fakes
        del sys.modules[name]

    class SingleMaskDecoder(DecoderOnnxModel):
        # multimask_output=False == mask token 0 (upstream picks argmax over all 4 instead)
        def select_masks(self, masks, iou_preds, num_points):
            return masks[:, :1], iou_preds[:, :1]

    name = "efficientvit-sam-l0"
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    sam = create_efficientvit_sam_model(name, True, str(args.checkpoint)).eval()
    predictor = EfficientViTSamPredictor(sam)

    # --- export ---
    enc_path, dec_path = out / "encoder.onnx", out / "decoder.onnx"
    enc_size = sam.image_size[1]  # 512 for L0
    with torch.no_grad():
        torch.onnx.export(
            EncoderOnnxModel(sam),
            (torch.randn(1, 3, enc_size, enc_size),),
            str(enc_path),
            input_names=["input_image"],
            output_names=["image_embeddings"],
            dynamic_axes={"input_image": {0: "batch_size"}},
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
        emb = sam.prompt_encoder.image_embedding_size
        dummy = {
            "image_embeddings": torch.randn(1, sam.prompt_encoder.embed_dim, *emb),
            "point_coords": torch.randint(0, 1024, (1, 2, 2), dtype=torch.float),
            "point_labels": torch.tensor([[2, 3]], dtype=torch.float),
        }
        torch.onnx.export(
            SingleMaskDecoder(sam, return_single_mask=True),
            tuple(dummy.values()),
            str(dec_path),
            input_names=list(dummy),
            output_names=["low_res_masks", "iou_predictions"],
            dynamic_axes={
                "image_embeddings": {0: "batch_size"},
                "point_coords": {0: "batch_size", 1: "num_points"},
                "point_labels": {0: "batch_size", 1: "num_points"},
            },
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    # torch.onnx.export tracing leaves the model in a state that no longer matches the
    # ONNX graphs (encoder max diff 1.02 vs 1e-5 on a fresh model), so reload for parity.
    sam = create_efficientvit_sam_model(name, True, str(args.checkpoint)).eval()
    predictor = EfficientViTSamPredictor(sam)

    enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dsn = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

    # --- parity ---
    coco = json.loads((args.coco_dir / "annotations/instances_val2017.json").read_text())
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    selection = select_prompts(coco["annotations"])
    d_emb, d_mask, d_low, d_iou, ious, rows = [], [], [], [], [], []
    for image_id, anns in selection:
        img = np.array(Image.open(args.coco_dir / "val2017" / files[image_id]).convert("RGB"))
        captured = []
        hook = sam.image_encoder.register_forward_pre_hook(lambda _m, a: captured.append(a[0]))
        predictor.set_image(img)
        hook.remove()
        emb_o = enc.run(None, {"input_image": captured[0].numpy()})[0]
        d_emb.append(float(np.abs(emb_o - predictor.features.numpy()).max()))
        for a in anns:
            x, y, w, h = a["bbox"]
            box = np.array([x, y, x + w, y + h], dtype=np.float32)
            m_t, iou_t, low_t = predictor.predict(box=box, multimask_output=False, return_logits=True)
            coords = predictor.apply_boxes(box).reshape(1, 2, 2).astype(np.float32)
            low_o, iou_o = dsn.run(
                None,
                {
                    "image_embeddings": emb_o,  # ONNX encoder -> ONNX decoder (full pipeline)
                    "point_coords": coords,
                    "point_labels": np.array([[2, 3]], np.float32),
                },
            )
            with torch.no_grad():  # same upstream postprocess as the PyTorch path
                m_o = sam.postprocess_masks(
                    torch.from_numpy(low_o), predictor.input_size, predictor.original_size
                ).numpy()[0]
            thr = sam.mask_threshold
            miou = mask_iou(m_t[0] > thr, m_o[0] > thr)
            d_mask.append(float(np.abs(m_t[0] - m_o[0]).max()))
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
        "model": "EfficientViT-SAM-L0",
        "variant_name": "efficientvit-sam-l0",
        "repo": "https://github.com/mit-han-lab/efficientvit",
        "repo_commit": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "licence": "Apache-2.0 (repo LICENSE; HF weights card also apache-2.0)",
        "checkpoint_source": "https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt",
        "checkpoint_sha256": sha256(args.checkpoint),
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
        "prompt": "box -> 2 corner points, labels 2 (top-left) and 3 (bottom-right), in the 1024 "
        "longest-side frame (predictor.apply_boxes: scaled by rounded_new_size/orig_size); single "
        "mask (token 0 = multimask_output=False); no mask input. Encoder input is the preprocessed "
        "tensor: resize longest side to 512 (PIL), (x/255 - mean/255)/(std/255) with mean "
        "[123.675,116.28,103.53], std [58.395,57.12,57.375], zero-pad bottom/right to 512x512. "
        "Decoder returns 256x256 low-res logits; postprocess (bilinear to 1024, crop to input size, "
        "bilinear to original size) is outside the graph.",
        "selection_rule": f"image ids: ascending ids in val2017 instances with >=1 qualifying "
        f"annotation, first {IMAGES}; boxes: per image first {BOXES_PER_IMAGE} qualifying "
        f"annotations by ascending annotation id. Qualifying: iscrowd=0, bbox w>={MIN_BOX_SIDE} "
        f"and h>={MIN_BOX_SIDE}.",
        "image_ids": [i for i, _ in selection],
        "n_images": len(selection),
        "n_prompts": len(rows),
        "parity": {
            "note": "PyTorch = EfficientViTSamPredictor.predict(box, multimask_output=False, "
            "return_logits=True); ONNX = encoder.onnx -> decoder.onnx (CPUExecutionProvider) -> "
            "model.postprocess_masks. Masks are logits at original image size, binarized at 0.0.",
            "max_abs_diff_encoder_embeddings": max(d_emb),
            "max_abs_diff_mask_logits": max(d_mask),
            "max_abs_diff_low_res_logits": max(d_low),
            "max_abs_diff_iou_predictions": max(d_iou),
            "mask_agreement_iou_mean": float(np.mean(ious)),
            "mask_agreement_iou_min": float(np.min(ious)),
        },
        "prompts": rows,
    }
    (out / "parity.json").write_text(json.dumps(report, indent=2))
    g = report["parity"]
    (out / "parity.md").write_text(
        f"# EfficientViT-SAM-L0 ONNX parity\n\n"
        f"- variant: {report['variant_name']}\n"
        f"- {report['n_images']} val2017 images, {report['n_prompts']} GT box prompts\n"
        f"- selection: {report['selection_rule']}\n"
        f"- image ids: {report['image_ids']}\n"
        f"- licence: {report['licence']} ({report['repo']} @ {report['repo_commit'][:10]})\n"
        f"- checkpoint: {report['checkpoint_source']} sha256 {report['checkpoint_sha256']}\n"
        f"- params (M): {report['params_millions']}\n"
        f"- artifact bytes: {report['artifact_bytes']}\n\n"
        f"| metric | value |\n| --- | --- |\n"
        + "".join(f"| {k} | {v:.6g} |\n" for k, v in g.items() if isinstance(v, float))
        + "\nGraph I/O and prompt format: see parity.json.\n"
    )
    print(json.dumps({k: report[k] for k in ("params_millions", "artifact_bytes", "parity", "graphs")}, indent=2))


if __name__ == "__main__":
    main()
