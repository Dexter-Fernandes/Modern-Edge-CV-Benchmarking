"""Relative monocular depth on the NYU Depth V2 test split (Depth Anything V2 Small).

Protocol, exactly as implemented here (a MiDaS / Depth Anything style relative-depth evaluation):
  1. Input: plain bicubic resize to 518x518 (no aspect preservation), RGB/255, ImageNet mean/std.
  2. The model outputs relative inverse depth (disparity, larger = closer), 518x518. It is resized
     back to the GT resolution (480x640) with bilinear interpolation, in the timed postprocess.
  3. GT: the in-painted labelled depth from the 654-image official test split (uint16 millimetres,
     converted to metres). Valid pixels = inside the standard Eigen crop (rows 45:471, cols 41:601)
     and 1e-3 < depth < 10 m.
  4. Per image, a least-squares scale s and shift t are fitted over the valid pixels in DISPARITY
     space: s * pred + t ~= 1 / gt. Disparity is clamped to [1/10, 1/1e-3] and inverted to depth.
     Failed fits (fewer than 2 valid pixels, constant prediction, or s <= 0, i.e. the prediction
     anti-correlates with GT) fall back to s = 0, t = mean(1/gt) (a constant-depth baseline); they
     are counted in `fit_failures`, never dropped.
  5. AbsRel = mean(|d - d*| / d*) and delta1 = mean(max(d/d*, d*/d) < 1.25) over valid pixels,
     computed per image, then averaged over images.

The Depth Anything V2 paper reports zero-shot relative-depth NYU numbers, but we cannot verify here
that its alignment, crop and clamping match step for step, so this module does not claim a match.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import Task, register_task

SIZE_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
SIZE_STD = np.array([0.229, 0.224, 0.225], np.float32)
EIGEN_CROP = (slice(45, 471), slice(41, 601))  # rows, cols on 480x640
GT_SHAPE = (480, 640)
MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0
ROOT = Path("nyuv2")


@dataclass(frozen=True)
class DepthRecord:
    image_id: int
    path: Path


def load_records(data_dir: str | Path, *, max_images: int | None = None) -> list[DepthRecord]:
    base = Path(data_dir) / ROOT
    ids_file = base / "test_ids.json"
    if not ids_file.exists():
        raise ValueError(f"Missing NYU test ids: {ids_file}. Run prepare-data --dataset nyuv2.")
    ids = json.loads(ids_file.read_text())[:max_images]
    return [DepthRecord(int(i), base / "images" / f"{int(i):04d}.png") for i in ids]


def preprocess(path: str | Path, input_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    import cv2

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")
    height, width = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_CUBIC)
    tensor = (rgb.astype(np.float32) / 255.0 - SIZE_MEAN) / SIZE_STD
    return tensor.transpose(2, 0, 1)[None].copy(), (height, width)


def postprocess(outputs: Any, info: tuple[int, int], **_: Any) -> list[dict[str, Any]]:
    """Resize the relative inverse depth back to the image (GT) resolution, bilinear."""
    import cv2

    height, width = info
    disparity = np.asarray(outputs[0], dtype=np.float32).reshape(outputs[0].shape[-2:])
    return [{"pred": cv2.resize(disparity, (width, height), interpolation=cv2.INTER_LINEAR)}]


def valid_mask(gt_m: np.ndarray) -> np.ndarray:
    """Eigen crop and 1e-3 < depth < 10 m."""
    if gt_m.shape != GT_SHAPE:
        raise ValueError(f"Expected {GT_SHAPE} depth maps for the Eigen crop, got {gt_m.shape}")
    crop = np.zeros(GT_SHAPE, bool)
    crop[EIGEN_CROP] = True
    return crop & (gt_m > MIN_DEPTH) & (gt_m < MAX_DEPTH)


def fit_scale_shift(pred: np.ndarray, gt_disparity: np.ndarray) -> tuple[float, float, bool]:
    """Least squares s, t with s * pred + t ~= gt_disparity. Returns (s, t, ok); see module docstring."""
    fallback = (0.0, float(gt_disparity.mean()) if gt_disparity.size else 0.0, False)
    if pred.size < 2 or np.ptp(pred) == 0:
        return fallback
    design = np.stack([pred, np.ones_like(pred)], axis=1).astype(np.float64)
    (scale, shift), *_ = np.linalg.lstsq(design, gt_disparity.astype(np.float64), rcond=None)
    if not np.isfinite([scale, shift]).all() or scale <= 0:
        return fallback
    return float(scale), float(shift), True


def depth_metrics(pred_disparity: np.ndarray, gt_m: np.ndarray) -> dict[str, float | bool]:
    mask = valid_mask(gt_m)
    gt = gt_m[mask].astype(np.float64)
    scale, shift, ok = fit_scale_shift(pred_disparity[mask], 1.0 / gt)
    disparity = np.clip(scale * pred_disparity[mask].astype(np.float64) + shift, 1.0 / MAX_DEPTH, 1.0 / MIN_DEPTH)
    depth = 1.0 / disparity
    return {
        "AbsRel": float(np.mean(np.abs(depth - gt) / gt)),
        "delta1": float(np.mean(np.maximum(depth / gt, gt / depth) < 1.25)),
        "fit_ok": ok,
    }


def write_predictions(output_dir: Path, predictions: list[dict[str, Any]]) -> Path:
    path = output_dir / "predictions.depth.npz"
    np.savez(path, **{str(p["image_id"]): p["pred"] for p in predictions})  # float32, GT resolution
    return path


def evaluate(data_dir: str | Path, predictions_path: Path, image_ids: list[int]) -> dict[str, float]:
    import cv2

    base = Path(data_dir) / ROOT / "depths"
    scores = []
    with np.load(predictions_path) as predictions:
        for image_id in image_ids:
            raw = cv2.imread(str(base / f"{image_id:04d}.png"), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise ValueError(f"Missing NYU depth map: {base / f'{image_id:04d}.png'}")
            scores.append(depth_metrics(predictions[str(image_id)], raw.astype(np.float64) / 1000.0))
    return {
        "AbsRel": float(np.mean([s["AbsRel"] for s in scores])),
        "delta1": float(np.mean([s["delta1"] for s in scores])),
        "fit_failures": float(sum(not s["fit_ok"] for s in scores)),
    }


register_task(
    Task(
        name="depth",
        model_functions=lambda model_config: (preprocess, postprocess),
        evaluate=evaluate,
        metric_columns=("AbsRel", "delta1", "fit_failures"),
        load_records=load_records,
        write_predictions=write_predictions,
    )
)
