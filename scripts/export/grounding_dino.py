"""Export IDEA-Research/grounding-dino-tiny to ONNX (fixed 800x800 input, fixed COCO-80 prompt)
and write a PyTorch-vs-ONNX parity report.

Design: the text side (BERT + projection) is PRECOMPUTED once and baked into the graph as
constants, so the ONNX graph takes only `pixel_values` and its timing EXCLUDES text encoding.
The 80 COCO names tokenise to <=256 tokens, so one chunk suffices (chunk_names handles overflow).

Run: flock .../heavy.lock python scripts/export/grounding_dino.py --out <artifact dir>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import AutoTokenizer, GroundingDinoForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from edgecvbench.gdino_prompt import chunk_names, token_spans  # noqa: E402
from transformers.models.grounding_dino import modeling_grounding_dino as mg  # noqa: E402

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
SIZE = 800
CONF = 0.2
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
COCO = os.environ.get("COCO_DIR", "data/coco")  # repo-relative default; set COCO_DIR to override


# The tracer records the encoder's reference-point grid as float64, which ORT's GridSample
# kernel rejects; cast the grid to the input dtype.
_grid_sample = torch.nn.functional.grid_sample
torch.nn.functional.grid_sample = lambda x, g, **k: _grid_sample(x, g.to(x.dtype), **k)


def preprocess(path):
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].copy()


class TextStub(torch.nn.Module):
    def __init__(self, feats):
        super().__init__()
        self.register_buffer("feats", feats)

    def forward(self, *a, **k):
        return SimpleNamespace(last_hidden_state=self.feats)


class FixedPrompt(torch.nn.Module):
    """pixel_values -> (logits, pred_boxes) with the text branch replaced by precomputed features."""

    def __init__(self, model, tok):
        super().__init__()
        self.model = model
        self.ids, self.tt = tok["input_ids"], tok["token_type_ids"]
        with torch.no_grad():
            masks, pos = mg.generate_masks_with_special_tokens_and_transfer_map(
                self.ids, model.model.special_tokens)
            feats = model.model.text_backbone(
                self.ids, masks[:, None], self.tt, pos, return_dict=True).last_hidden_state
            self.feats = model.model.text_projection(feats)
        # Stub BERT + projection: the real graph never sees the text encoder.
        model.model.text_backbone = TextStub(self.feats)
        model.model.text_projection = torch.nn.Identity()

    def forward(self, pixel_values):
        o = self.model(pixel_values=pixel_values, input_ids=self.ids, token_type_ids=self.tt)
        return o.logits, o.pred_boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    cats = json.load(open(f"{COCO}/annotations/instances_val2017.json"))["categories"]
    names = [c["name"] for c in sorted(cats, key=lambda c: c["id"])]
    tk = AutoTokenizer.from_pretrained(MODEL_ID)
    counts = [len(tk(n + ".", add_special_tokens=False).input_ids) for n in names]
    chunks = chunk_names(counts)
    assert len(chunks) == 1, f"prompt needs {len(chunks)} chunks; export one graph per chunk"
    prompt = " ".join(n + "." for n in names)
    tok = tk(prompt, return_tensors="pt")
    n_tok = tok["input_ids"].shape[1]
    assert n_tok == 2 + sum(counts), "per-name tokenisation differs from joint tokenisation"
    json.dump({"prompt": prompt, "num_tokens": n_tok, "max_text_len": 256, "chunks": chunks,
               "class_names": names, "class_token_spans": token_spans(counts, chunks[0]),
               "image_size": SIZE, "mean": MEAN.tolist(), "std": STD.tolist(),
               "text_encoding_in_graph": False},
              open(a.out / "prompt.json", "w"), indent=1)

    model = GroundingDinoForObjectDetection.from_pretrained(MODEL_ID).eval()
    wrap = FixedPrompt(model, tok).eval()
    dummy = torch.zeros(1, 3, SIZE, SIZE)
    onnx_path = a.out / "grounding_dino_tiny_800.onnx"
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(wrap, (dummy,), str(onnx_path), input_names=["pixel_values"],
                          output_names=["logits", "pred_boxes"], opset_version=a.opset,
                          dynamo=False)
    print(f"exported in {time.time() - t:.0f}s: {onnx_path.stat().st_size / 1e6:.0f} MB")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    imgs = sorted(Path(f"{COCO}/val2017").glob("*.jpg"))[: a.images]
    rows = []
    for p in imgs:
        x = preprocess(p)
        with torch.no_grad():
            tl, tb = (v.numpy() for v in wrap(torch.from_numpy(x)))
        ol, ob = sess.run(None, {"pixel_values": x})
        valid = np.isfinite(tl)  # logits beyond the real tokens are padded with -inf
        assert (valid == np.isfinite(ol)).all()
        # Query order is unstable (top-k over near-tied proposals), so also compare confident
        # detections order-invariantly: each PyTorch query scoring > CONF is matched to the
        # nearest ONNX query by box; report the worst box and score gap over matches.
        ts = (1 / (1 + np.exp(-tl[0, :, :n_tok]))).max(1)
        os_ = (1 / (1 + np.exp(-ol[0, :, :n_tok]))).max(1)
        sel = np.where(ts > CONF)[0]
        d = np.abs(tb[0][sel][:, None, :] - ob[0][None]).max(2)
        j = d.argmin(1)
        rows.append({"image": p.name,
                     "max_abs_logits": float(np.abs(tl[valid] - ol[valid]).max()),
                     "max_abs_boxes": float(np.abs(tb - ob).max()),
                     "n_confident": int(len(sel)),
                     "matched_max_abs_boxes": float(d.min(1).max()) if len(sel) else 0.0,
                     "matched_max_abs_score": float(np.abs(ts[sel] - os_[j]).max()) if len(sel) else 0.0})
        print(rows[-1], flush=True)
    rep = {"model": MODEL_ID, "licence": "apache-2.0", "onnx": onnx_path.name, "opset": a.opset,
           "num_images": len(rows), "logits_compared_on": "finite (non -inf) entries, 195 tokens",
           "max_abs_logits": max(r["max_abs_logits"] for r in rows),
           "max_abs_boxes": max(r["max_abs_boxes"] for r in rows),
           "note": "index-wise diffs are inflated by top-k query reordering; matched_* compare "
                   f"PyTorch queries with score > {CONF} to their nearest ONNX query by box",
           "conf": CONF,
           "n_confident": sum(r["n_confident"] for r in rows),
           "matched_max_abs_boxes": max(r["matched_max_abs_boxes"] for r in rows),
           "matched_max_abs_score": max(r["matched_max_abs_score"] for r in rows), "per_image": rows,
           "torch": torch.__version__, "onnxruntime": ort.__version__}
    json.dump(rep, open(a.out / "parity_report.json", "w"), indent=1)
    print({k: v for k, v in rep.items() if k.startswith(("max_", "matched_", "n_conf"))})


if __name__ == "__main__":
    main()
