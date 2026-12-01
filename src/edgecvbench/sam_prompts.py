"""Pure helpers for SAM-style box prompts and parity checks (numpy only)."""

from __future__ import annotations

import numpy as np

MIN_BOX_SIDE = 32  # px; skips tiny GT boxes whose masks are mostly noise
IMAGES = 20
BOXES_PER_IMAGE = 3


def qualifying_by_image(annotations: list[dict]) -> dict[int, list[dict]]:
    """Qualifying = iscrowd == 0 and COCO bbox [x, y, w, h] with w, h >= MIN_BOX_SIDE.
    Per image, annotations are in ascending annotation id."""
    by_image: dict[int, list[dict]] = {}
    for ann in sorted(annotations, key=lambda a: a["id"]):
        _, _, w, h = ann["bbox"]
        if ann.get("iscrowd", 0) == 0 and w >= MIN_BOX_SIDE and h >= MIN_BOX_SIDE:
            by_image.setdefault(ann["image_id"], []).append(ann)
    return by_image


def select_prompts(
    annotations: list[dict], n_images: int = IMAGES, per_image: int = BOXES_PER_IMAGE
) -> list[tuple[int, list[dict]]]:
    """Deterministic selection: ascending image ids that have a qualifying annotation;
    per image, the first `per_image` qualifying annotations by ascending annotation id."""
    by_image = qualifying_by_image(annotations)
    return [(i, by_image[i][:per_image]) for i in sorted(by_image)[:n_images]]


def xywh_to_xyxy(bbox) -> np.ndarray:
    x, y, w, h = bbox
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def box_to_onnx_prompt(box_xyxy, orig_hw, longest_side: int = 1024):
    """Box in original pixels -> decoder inputs (point_coords [1,2,2], point_labels [1,2]).
    Box corners are points labelled 2 (top-left) and 3 (bottom-right). Scaling follows SAM's
    ResizeLongestSide.apply_coords: per-axis new/old size with sizes rounded as int(x + 0.5)."""
    h, w = orig_hw
    scale = longest_side / max(h, w)
    new_h, new_w = int(h * scale + 0.5), int(w * scale + 0.5)
    coords = np.asarray(box_xyxy, dtype=np.float64).reshape(2, 2) * [new_w / w, new_h / h]
    labels = np.array([[2, 3]], dtype=np.float32)
    return coords[None].astype(np.float32), labels


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks; two empty masks agree perfectly."""
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)
