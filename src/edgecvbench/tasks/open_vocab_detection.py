"""Open-vocabulary detection: Grounding DINO with the fixed 80-name COCO prompt, scored with COCO AP.

Closed-set models (YOLO etc.) in the same config go through the normal detection functions, so they are
evaluated on the same image ids. Timing covers image preprocessing, the ONNX graph and postprocessing;
text encoding is NOT timed: the BERT text side is precomputed and baked into the graph as constants (E4a).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from .. import detection
from ..detection import COCO80_TO_91, DetectionError, ScaleFillInfo
from . import Task, register_task
from .detection import evaluate, model_functions as detection_model_functions

PROMPT_FILE = Path(__file__).with_name("grounding_dino_coco_prompt.json")


@dataclass(frozen=True)
class GroundingDinoPrompt:
    num_tokens: int
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    class_token_spans: tuple[tuple[int, int], ...]  # half-open token ranges, trailing "." excluded


def load_prompt(path: str | Path = PROMPT_FILE) -> GroundingDinoPrompt:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return GroundingDinoPrompt(
        num_tokens=data["num_tokens"],
        image_size=data["image_size"],
        mean=tuple(data["mean"]),
        std=tuple(data["std"]),
        class_token_spans=tuple((a, b) for a, b in data["class_token_spans"]),
    )


def model_functions(model_config: dict[str, Any]):
    if model_config.get("family") == "grounding_dino":
        prompt = load_prompt()
        return partial(preprocess_grounding_dino, prompt=prompt), partial(postprocess_grounding_dino, prompt=prompt)
    return detection_model_functions(model_config)


def preprocess_grounding_dino(path: str | Path, input_size: int, *, prompt: GroundingDinoPrompt):
    """Plain square resize (no padding, aspect ratio distorted) plus ImageNet mean/std. input_size is ignored."""
    del input_size
    detection.ensure_vision_dependencies()
    cv2, np = detection.cv2, detection.np
    image = cv2.imread(str(path))
    if image is None:
        raise DetectionError(f"Failed to read image: {path}")
    height, width = image.shape[:2]
    size = prompt.image_size
    rgb = cv2.cvtColor(cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    tensor = (rgb.astype(np.float32) / 255.0 - np.asarray(prompt.mean, np.float32)) / np.asarray(prompt.std, np.float32)
    return np.transpose(tensor, (2, 0, 1))[None, ...].astype(np.float32), ScaleFillInfo(width, height, size)


def postprocess_grounding_dino(
    outputs: Any,
    info: ScaleFillInfo,
    *,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
    prompt: GroundingDinoPrompt,
) -> list[dict[str, Any]]:
    """logits (1,Q,256) + pred_boxes (1,Q,4 normalized cxcywh) -> COCO detections.

    Per-class score = max over the class's name tokens of sigmoid(logit) (the trailing "." is excluded).
    The top max_detections (query, class) pairs at or above the threshold are kept; no NMS (DETR-style).
    """
    del iou_threshold
    detection.ensure_vision_dependencies()
    np = detection.np
    logits, boxes = (outputs["logits"], outputs["pred_boxes"]) if isinstance(outputs, dict) else outputs[:2]
    logits = np.asarray(logits)[0, :, : prompt.num_tokens].astype(np.float64)
    boxes = np.asarray(boxes)[0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    scores = np.stack([probs[:, a:b].max(axis=1) for a, b in prompt.class_token_spans], axis=1)  # (Q, 80)

    flat = scores.ravel()
    order = np.argsort(-flat, kind="stable")[:max_detections]
    order = order[flat[order] >= confidence_threshold]
    if order.size == 0:
        return []
    query, cls = np.divmod(order, scores.shape[1])

    cx, cy, w, h = (boxes[query, i] for i in range(4))
    x1 = np.clip((cx - w / 2) * info.original_width, 0, info.original_width)
    x2 = np.clip((cx + w / 2) * info.original_width, 0, info.original_width)
    y1 = np.clip((cy - h / 2) * info.original_height, 0, info.original_height)
    y2 = np.clip((cy + h / 2) * info.original_height, 0, info.original_height)
    return [
        {
            "bbox": [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])],
            "score": float(flat[order[i]]),
            "category_id": COCO80_TO_91[int(cls[i])],
        }
        for i in range(order.size)
    ]


register_task(
    Task(
        name="open_vocab_detection",
        model_functions=model_functions,
        evaluate=evaluate,
        metric_columns=("AP", "AP50", "AP75", "APs", "APm", "APl"),
    )
)
