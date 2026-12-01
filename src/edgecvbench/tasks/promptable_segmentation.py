"""Promptable segmentation (SAM family): GT COCO boxes in, instance masks out, scored by mIoU.

A model is two graphs, an image encoder and a box-prompt decoder (config `stages`). The pipeline
adapter below runs both per image and reports per-stage latency; everything model-specific
(artifact names, mean/std, input size) comes from the model's config entry, so another SAM-style
model needs only config. Prompts are the qualifying GT boxes from `sam_prompts` (iscrowd=0,
bbox w,h >= 32 px). Mean IoU is over boxes, against `annToMask` ground truth, overall and by
COCO area bucket (small < 32^2 <= medium < 96^2 <= large).
"""

from __future__ import annotations

import json
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..evaluation import EvaluationError
from ..sam_prompts import box_to_onnx_prompt, qualifying_by_image, xywh_to_xyxy
from . import Task, register_task

DEFAULT_MEAN = (123.675, 116.28, 103.53)
DEFAULT_STD = (58.395, 57.12, 57.375)
SIZE_BUCKETS = (("small", 32**2), ("medium", 96**2), ("large", float("inf")))
METRIC_COLUMNS = (
    "mIoU",
    "mIoU_small",
    "mIoU_medium",
    "mIoU_large",
    "boxes_evaluated",
    "boxes_per_image",
)


def size_bucket(area: float) -> str:
    return next(name for name, limit in SIZE_BUCKETS if area < limit)


def resized_hw(orig_hw: tuple[int, int], longest_side: int) -> tuple[int, int]:
    """SAM ResizeLongestSide output size (same rounding as sam_prompts.box_to_onnx_prompt)."""
    h, w = orig_hw
    scale = longest_side / max(h, w)
    return int(h * scale + 0.5), int(w * scale + 0.5)


def normalize_and_pad(image_rgb: np.ndarray, size: int, mean, std) -> np.ndarray:
    """HWC uint8 RGB already resized so its longest side is <= size -> [1,3,size,size] f32,
    normalised then zero-padded bottom/right (as SAM's preprocess)."""
    x = (image_rgb.astype(np.float32) - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    out = np.zeros((3, size, size), np.float32)
    out[:, : x.shape[0], : x.shape[1]] = x.transpose(2, 0, 1)
    return out[None]


def lowres_to_original(logits: np.ndarray, orig_hw: tuple[int, int], side: int) -> np.ndarray:
    """[h,w] low-res mask logits -> original-size logits, as upstream EfficientViT-SAM `postprocess_masks`:
    bilinear to side x side, crop to the resized-image content, bilinear to (H, W) (half-pixel, no antialias)."""
    import cv2

    full = cv2.resize(np.ascontiguousarray(logits, np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
    crop_h, crop_w = resized_hw(orig_hw, side)
    return cv2.resize(full[:crop_h, :crop_w], (orig_hw[1], orig_hw[0]), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=2)
def _qualifying_boxes(annotation_path: str) -> dict[int, list[dict]]:
    payload = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    return qualifying_by_image(payload["annotations"])


def model_functions(model_config: dict[str, Any]):
    pre = model_config.get("preprocess", {})
    mean, std = pre.get("pixel_mean", DEFAULT_MEAN), pre.get("pixel_std", DEFAULT_STD)

    def preprocess(path: str | Path, input_size: int) -> tuple[dict[str, Any], dict[str, Any]]:
        from PIL import Image

        path = Path(path)
        longest = int(pre.get("longest_side", input_size))  # encoder input side
        prompt_side = int(pre.get("prompt_longest_side", longest))  # frame the decoder's points live in
        image_id = int(path.stem)
        # COCO layout: <data>/coco/val2017/<id>.jpg next to <data>/coco/annotations/
        anns = _qualifying_boxes(str(path.parent.parent / "annotations" / "instances_val2017.json")).get(
            image_id, []
        )
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        orig_hw = (image.height, image.width)
        new_h, new_w = resized_hw(orig_hw, longest)
        tensor = normalize_and_pad(np.asarray(image.resize((new_w, new_h), Image.BILINEAR)), longest, mean, std)
        prompts = [box_to_onnx_prompt(xywh_to_xyxy(a["bbox"]), orig_hw, prompt_side) for a in anns]
        return (
            {"image": tensor, "prompts": prompts, "orig_hw": orig_hw},
            {"ann_ids": [a["id"] for a in anns]},
        )

    def postprocess(outputs: list[np.ndarray], info: dict[str, Any], **_: Any) -> list[dict[str, Any]]:
        """Mask logits > 0 -> RLE, one entry per prompt box (deployment-side work; no scoring)."""
        from pycocotools import mask as mask_utils

        results = []
        for ann_id, logits in zip(info["ann_ids"], outputs):
            rle = mask_utils.encode(np.asfortranarray(logits > 0, dtype=np.uint8))
            rle["counts"] = rle["counts"].decode("ascii")
            results.append({"ann_id": ann_id, "segmentation": rle})
        return results

    return preprocess, postprocess


class PromptableSegmentationAdapter:
    """Runs the encoder and then the decoder once per box; records per-stage latency of the last call."""

    def __init__(self, encoder: Any, decoder: Any, decoder_io: dict[str, Any] | None = None) -> None:
        self.encoder, self.decoder = encoder, decoder
        # Defaults = MobileSAM's graph (full-size `masks` out, mask_input/orig_im_size in). EfficientViT-SAM's
        # decoder has only the three prompt inputs and ends at 256x256 logits: `lowres_side` then resizes
        # them to that square, crops to the image content and resizes to the original size on the host.
        io = decoder_io or {}
        self.output_name = io.get("output", "masks")
        self.extra_inputs = bool(io.get("extra_inputs", True))
        self.lowres_side = io.get("lowres_side")
        self._state = threading.local()
        self._mask_input = np.zeros((1, 1, 256, 256), np.float32)
        self._has_mask = np.zeros(1, np.float32)

    def infer(self, inputs: dict[str, Any]) -> list[np.ndarray]:
        start = time.perf_counter()
        embeddings = self.encoder.infer(inputs["image"])[0]
        encoder_ms = (time.perf_counter() - start) * 1000.0
        orig_hw = np.asarray(inputs["orig_hw"], np.float32)
        masks, decoder_ms = [], []
        for coords, labels in inputs["prompts"]:
            start = time.perf_counter()
            # Dict inputs; OpenVINO takes the dynamic num_points input as is (verified on a real run).
            feed = {"image_embeddings": embeddings, "point_coords": coords, "point_labels": labels}
            if self.extra_inputs:
                feed.update(mask_input=self._mask_input, has_mask_input=self._has_mask, orig_im_size=orig_hw)
            mask = np.asarray(self.decoder.infer(feed)[self.output_name])[0, 0]
            if self.lowres_side:  # host-side postprocess is part of the decoder stage's cost
                mask = lowres_to_original(mask, inputs["orig_hw"], int(self.lowres_side))
            decoder_ms.append((time.perf_counter() - start) * 1000.0)
            masks.append(mask)
        stages = {"encoder_ms": encoder_ms, "e2e_ms": encoder_ms + sum(decoder_ms)}
        if decoder_ms:  # per box; images without qualifying boxes have no decoder sample
            stages["decoder_ms"] = sum(decoder_ms) / len(decoder_ms)
        self._state.stages = stages
        return masks

    def pop_stage_ms(self) -> dict[str, float]:
        stages, self._state.stages = getattr(self._state, "stages", {}), {}
        return stages


def make_adapter(
    factory: Callable[[Path], Any], stage_paths: dict[str, Path], model_config: dict[str, Any] | None = None
) -> PromptableSegmentationAdapter:
    return PromptableSegmentationAdapter(
        factory(stage_paths["encoder"]),
        factory(stage_paths["decoder"]),
        (model_config or {}).get("decoder_io"),
    )


def evaluate(data_dir: str | Path, predictions_path: Path, image_ids: list[int]) -> dict[str, float | str]:
    annotation_path = Path(data_dir) / "coco" / "annotations" / "instances_val2017.json"
    if not annotation_path.exists():
        raise EvaluationError(f"Missing COCO annotations: {annotation_path}")
    try:
        from pycocotools import mask as mask_utils
        from pycocotools.coco import COCO
    except ImportError as exc:  # pragma: no cover
        raise EvaluationError('pycocotools is required. Install the vision extras: pip install -e ".[vision]"') from exc

    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(annotation_path))
    predictions = json.loads(Path(predictions_path).read_text(encoding="utf-8"))
    scores = score_predictions(
        predictions,
        lambda ann_id: (coco.annToRLE(coco.anns[ann_id]), float(coco.anns[ann_id]["area"])),
        mask_utils.iou,
    )
    return summarize_ious(scores, len(set(image_ids)))


def score_predictions(predictions: list[dict], gt_lookup: Callable, iou_func: Callable) -> list[tuple[str, float]]:
    """(size bucket, IoU) per predicted mask. gt_lookup(ann_id) -> (gt RLE, COCO area)."""
    scores = []
    for pred in predictions:
        gt_rle, area = gt_lookup(pred["ann_id"])
        iou = float(iou_func([pred["segmentation"]], [gt_rle], [0])[0][0])
        scores.append((size_bucket(area), iou))
    return scores


def summarize_ious(scores: list[tuple[str, float]], n_images: int) -> dict[str, float | str]:
    def mean(values: list[float]) -> float | str:
        return round(sum(values) / len(values), 4) if values else ""  # "" = no boxes in this bucket

    result: dict[str, float | str] = {"mIoU": mean([iou for _, iou in scores])}
    for name, _ in SIZE_BUCKETS:
        result[f"mIoU_{name}"] = mean([iou for bucket, iou in scores if bucket == name])
    result["boxes_evaluated"] = len(scores)
    result["boxes_per_image"] = round(len(scores) / n_images, 3) if n_images else ""
    return result


register_task(
    Task(
        name="promptable_segmentation",
        model_functions=model_functions,
        evaluate=evaluate,
        metric_columns=METRIC_COLUMNS,
        # Sync only: the two-stage pipeline has no native async path yet.
        runtime_device_modes=(
            ("onnxruntime", "cpu", "sync"),
            ("onnxruntime", "cuda", "sync"),
            ("openvino", "cpu", "sync"),
            ("tensorrt_fp16", "cuda", "sync"),
        ),
        make_adapter=make_adapter,
    )
)
