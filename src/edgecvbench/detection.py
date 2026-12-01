from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - exercised only in incomplete runtime envs
    cv2 = None
    np = None


class DetectionError(ValueError):
    """Raised when detection preprocessing or postprocessing cannot complete."""


COCO80_TO_91 = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
]


@dataclass(frozen=True)
class ImageRecord:
    image_id: int
    file_name: str
    path: Path
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class LetterboxInfo:
    ratio: float
    pad_x: float
    pad_y: float
    original_width: int
    original_height: int
    input_size: int


@dataclass(frozen=True)
class ScaleFillInfo:
    original_width: int
    original_height: int
    input_size: int


def ensure_vision_dependencies() -> None:
    if cv2 is None or np is None:
        raise DetectionError(
            "Detection preprocessing requires numpy and opencv-python-headless. "
            'Install the vision extras with: pip install -e ".[vision]"'
        )


def load_coco_image_records(data_dir: str | Path, *, max_images: int | None = None) -> list[ImageRecord]:
    annotation_path = Path(data_dir) / "coco" / "annotations" / "instances_val2017.json"
    image_root = Path(data_dir) / "coco" / "val2017"
    if not annotation_path.exists():
        raise DetectionError(f"Missing COCO annotations: {annotation_path}")
    if not image_root.exists():
        raise DetectionError(f"Missing COCO image directory: {image_root}")

    with annotation_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    records = []
    for image in payload.get("images", []):
        record = ImageRecord(
            image_id=int(image["id"]),
            file_name=image["file_name"],
            path=image_root / image["file_name"],
            width=image.get("width"),
            height=image.get("height"),
        )
        if record.path.exists():
            records.append(record)
        if max_images is not None and len(records) >= max_images:
            break

    if not records:
        raise DetectionError(f"No COCO images were found under: {image_root}")
    return records


def preprocess_image(path: str | Path, input_size: int) -> tuple[Any, LetterboxInfo]:
    ensure_vision_dependencies()
    image = cv2.imread(str(path))
    if image is None:
        raise DetectionError(f"Failed to read image: {path}")

    original_height, original_width = image.shape[:2]
    ratio = min(input_size / original_width, input_size / original_height)
    resized_width = int(round(original_width * ratio))
    resized_height = int(round(original_height * ratio))
    pad_x = (input_size - resized_width) / 2
    pad_y = (input_size - resized_height) / 2

    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    top = int(round(pad_y - 0.1))
    left = int(round(pad_x - 0.1))
    canvas[top : top + resized_height, left : left + resized_width] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

    return tensor, LetterboxInfo(
        ratio=ratio,
        pad_x=pad_x,
        pad_y=pad_y,
        original_width=original_width,
        original_height=original_height,
        input_size=input_size,
    )


def preprocess_rtdetr_image(path: str | Path, input_size: int) -> tuple[Any, ScaleFillInfo]:
    ensure_vision_dependencies()
    image = cv2.imread(str(path))
    if image is None:
        raise DetectionError(f"Failed to read image: {path}")

    original_height, original_width = image.shape[:2]
    resized = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

    return tensor, ScaleFillInfo(
        original_width=original_width,
        original_height=original_height,
        input_size=input_size,
    )


def postprocess_yolo_output(
    outputs: list[Any],
    info: LetterboxInfo,
    *,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> list[dict[str, Any]]:
    ensure_vision_dependencies()
    if not outputs:
        return []

    predictions = np.asarray(outputs[0])
    if predictions.ndim == 3:
        predictions = predictions[0]
    if predictions.ndim != 2:
        raise DetectionError(f"Unsupported YOLO output shape: {predictions.shape}")
    if predictions.shape[0] in {84, 85, 116}:
        predictions = predictions.T
    if predictions.shape[1] < 6:
        raise DetectionError(f"Unsupported YOLO output shape: {predictions.shape}")
    if predictions.shape[1] == 6:
        return _postprocess_yolo_xyxy_class_output(
            predictions,
            info,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )

    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]
    # Multi-label candidates (one per class above threshold), as Ultralytics validation does.
    box_index, class_ids = np.nonzero(class_scores >= confidence_threshold)
    if box_index.size == 0:
        return []
    scores = class_scores[box_index, class_ids]
    boxes_xywh = boxes_xywh[box_index]

    boxes_xyxy = _xywh_to_xyxy(boxes_xywh)
    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - info.pad_x) / info.ratio
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - info.pad_y) / info.ratio
    boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0, info.original_width)
    boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0, info.original_height)

    # Class-aware NMS: offset boxes per class so different classes never suppress each other.
    offset = class_ids[:, None].astype(boxes_xyxy.dtype) * 8192.0
    selected = non_max_suppression(boxes_xyxy + offset, scores, iou_threshold, max_detections)
    detections = []
    for index in selected:
        x1, y1, x2, y2 = boxes_xyxy[index].tolist()
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        detections.append(
            {
                "bbox": [float(x1), float(y1), float(width), float(height)],
                "score": float(scores[index]),
                "category_id": COCO80_TO_91[int(class_ids[index])],
            }
        )
    return detections


def postprocess_rtdetr_output(
    outputs: list[Any],
    info: ScaleFillInfo,
    *,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> list[dict[str, Any]]:
    del iou_threshold
    ensure_vision_dependencies()
    if not outputs:
        return []

    predictions = np.asarray(outputs[0])
    if predictions.ndim == 3:
        predictions = predictions[0]
    if predictions.ndim != 2 or predictions.shape[1] != 6:
        raise DetectionError(f"Unsupported RT-DETR output shape: {predictions.shape}")

    scores = predictions[:, 4]
    class_ids = predictions[:, 5].astype(int)
    keep = scores >= confidence_threshold
    if not np.any(keep):
        return []

    boxes_xywh = predictions[keep, :4]
    scores = scores[keep]
    class_ids = class_ids[keep]

    boxes_xyxy = _xywh_to_xyxy(boxes_xywh)
    boxes_xyxy[:, [0, 2]] *= info.original_width
    boxes_xyxy[:, [1, 3]] *= info.original_height
    boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0, info.original_width)
    boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0, info.original_height)

    detections = []
    for index in range(min(len(boxes_xyxy), max_detections)):
        class_id = int(class_ids[index])
        if class_id < 0 or class_id >= len(COCO80_TO_91):
            continue
        x1, y1, x2, y2 = boxes_xyxy[index].tolist()
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        detections.append(
            {
                "bbox": [float(x1), float(y1), float(width), float(height)],
                "score": float(scores[index]),
                "category_id": COCO80_TO_91[class_id],
            }
        )
    return detections


def postprocess_yolo_end2end_output(
    outputs: list[Any],
    info: LetterboxInfo,
    *,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> list[dict[str, Any]]:
    del iou_threshold
    ensure_vision_dependencies()
    if not outputs:
        return []

    predictions = np.asarray(outputs[0])
    if predictions.ndim == 3:
        predictions = predictions[0]
    if predictions.ndim != 2 or predictions.shape[1] != 6:
        raise DetectionError(f"Unsupported YOLO end-to-end output shape: {predictions.shape}")

    scores = predictions[:, 4]
    class_ids = predictions[:, 5].astype(int)
    keep = scores >= confidence_threshold
    if not np.any(keep):
        return []

    boxes_xyxy = predictions[keep, :4].copy()
    scores = scores[keep]
    class_ids = class_ids[keep]

    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - info.pad_x) / info.ratio
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - info.pad_y) / info.ratio
    boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0, info.original_width)
    boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0, info.original_height)

    detections = []
    for index in range(min(len(boxes_xyxy), max_detections)):
        class_id = int(class_ids[index])
        if class_id < 0 or class_id >= len(COCO80_TO_91):
            continue
        x1, y1, x2, y2 = boxes_xyxy[index].tolist()
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        detections.append(
            {
                "bbox": [float(x1), float(y1), float(width), float(height)],
                "score": float(scores[index]),
                "category_id": COCO80_TO_91[class_id],
            }
        )
    return detections


def _postprocess_yolo_xyxy_class_output(
    predictions: Any,
    info: LetterboxInfo,
    *,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> list[dict[str, Any]]:
    boxes_xyxy = predictions[:, :4].copy()
    scores = predictions[:, 4]
    class_ids = predictions[:, 5].astype(int)
    keep = scores >= confidence_threshold
    if not np.any(keep):
        return []

    boxes_xyxy = boxes_xyxy[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - info.pad_x) / info.ratio
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - info.pad_y) / info.ratio
    boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0, info.original_width)
    boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0, info.original_height)

    selected = non_max_suppression(boxes_xyxy, scores, iou_threshold, max_detections)
    detections = []
    for index in selected:
        class_id = int(class_ids[index])
        if class_id < 0 or class_id >= len(COCO80_TO_91):
            continue
        x1, y1, x2, y2 = boxes_xyxy[index].tolist()
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        detections.append(
            {
                "bbox": [float(x1), float(y1), float(width), float(height)],
                "score": float(scores[index]),
                "category_id": COCO80_TO_91[class_id],
            }
        )
    return detections


def non_max_suppression(boxes: Any, scores: Any, iou_threshold: float, max_detections: int) -> list[int]:
    ensure_vision_dependencies()
    if len(boxes) == 0:
        return []

    order = np.argsort(scores)[::-1]
    selected: list[int] = []

    while order.size > 0 and len(selected) < max_detections:
        current = int(order[0])
        selected.append(current)
        if order.size == 1:
            break

        ious = _box_iou(boxes[current], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]

    return selected


def _xywh_to_xyxy(boxes: Any) -> Any:
    converted = boxes.copy()
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return converted


def _box_iou(box: Any, boxes: Any) -> Any:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    box_area = np.maximum(0, box[2] - box[0]) * np.maximum(0, box[3] - box[1])
    boxes_area = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    union = box_area + boxes_area - intersection
    return intersection / np.maximum(union, 1e-9)
