from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any, Iterable


class EvaluationError(ValueError):
    """Raised when COCO evaluation cannot complete."""


COCO_METRIC_KEYS = ("AP", "AP50", "AP75", "APs", "APm", "APl")


def evaluate_coco_predictions(
    data_dir: str | Path,
    predictions_path: str | Path,
    *,
    image_ids: Iterable[int],
) -> dict[str, float]:
    annotation_path = Path(data_dir) / "coco" / "annotations" / "instances_val2017.json"
    if not annotation_path.exists():
        raise EvaluationError(f"Missing COCO annotations: {annotation_path}")

    image_id_list = sorted(set(int(image_id) for image_id in image_ids))
    if not image_id_list:
        raise EvaluationError("COCO evaluation requires at least one image id.")

    predictions = _load_predictions(predictions_path)
    if not predictions:
        return {key: 0.0 for key in COCO_METRIC_KEYS}

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:  # pragma: no cover - exercised only in incomplete envs
        raise EvaluationError(
            "pycocotools is required for COCO evaluation. "
            'Install the vision extras with: pip install -e ".[vision]"'
        ) from exc

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(str(annotation_path))
            coco_dt = coco_gt.loadRes(str(predictions_path))
            evaluator = COCOeval(coco_gt, coco_dt, "bbox")
            evaluator.params.imgIds = image_id_list
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
    except Exception as exc:
        raise EvaluationError(f"COCO evaluation failed: {exc}") from exc

    return {
        key: _round_metric(value)
        for key, value in zip(COCO_METRIC_KEYS, evaluator.stats[: len(COCO_METRIC_KEYS)])
    }


def _load_predictions(predictions_path: str | Path) -> list[dict[str, Any]]:
    path = Path(predictions_path)
    if not path.exists():
        raise EvaluationError(f"Missing predictions file: {path}")

    with path.open("r", encoding="utf-8") as handle:
        predictions = json.load(handle)

    if not isinstance(predictions, list):
        raise EvaluationError("COCO predictions file must contain a list.")
    return predictions


def _round_metric(value: Any) -> float:
    return round(float(value), 4)
