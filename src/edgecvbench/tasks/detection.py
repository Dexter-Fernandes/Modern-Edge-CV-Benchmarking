from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import detection
from ..evaluation import evaluate_coco_predictions
from . import Task, register_task


def model_functions(model_config: dict[str, Any]):
    family = model_config.get("family", "yolo")
    if family == "yolo":
        if model_config.get("head") == "end2end":
            return detection.preprocess_image, detection.postprocess_yolo_end2end_output
        return detection.preprocess_image, detection.postprocess_yolo_output
    if family == "transformer_detector":
        return detection.preprocess_rtdetr_image, detection.postprocess_rtdetr_output
    raise ValueError(f"Unsupported model family for {model_config['id']}: {family}")


def evaluate(data_dir: str | Path, predictions_path: Path, image_ids: list[int]) -> dict[str, float]:
    return evaluate_coco_predictions(data_dir, predictions_path, image_ids=image_ids)


register_task(
    Task(
        name="detection",
        model_functions=model_functions,
        evaluate=evaluate,
        metric_columns=("AP", "AP50", "AP75", "APs", "APm", "APl"),
    )
)
