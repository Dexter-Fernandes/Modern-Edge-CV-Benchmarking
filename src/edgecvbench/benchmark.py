from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable

from .config import summarize_config
from .detection import load_coco_image_records, postprocess_yolo_output, preprocess_image
from .models import expected_artifact_path
from .runtimes import OnnxRuntimeCpuAdapter, RuntimeAdapterError


class BenchmarkError(ValueError):
    """Raised when a real benchmark run cannot complete."""


@dataclass(frozen=True)
class BenchmarkSelection:
    model: str
    runtime: str
    device: str
    mode: str


def run_benchmark(
    config: dict[str, Any],
    *,
    data_dir: str | Path,
    models_dir: str | Path,
    output_dir: str | Path,
    selection: BenchmarkSelection,
    max_images: int,
    warmup_iterations: int | None = None,
    measurement_iterations: int | None = None,
    session_factory: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    if max_images < 1:
        raise BenchmarkError("--max-images must be at least 1.")
    if warmup_iterations is not None and warmup_iterations < 0:
        raise BenchmarkError("--warmup-iterations cannot be negative.")
    if measurement_iterations is not None and measurement_iterations < 1:
        raise BenchmarkError("--measurement-iterations must be at least 1.")

    if selection != BenchmarkSelection("yolov8n", "onnxruntime", "cpu", "sync"):
        raise BenchmarkError(
            "Only the first vertical slice is implemented: "
            "--model yolov8n --runtime onnxruntime --device cpu --mode sync"
        )

    try:
        return _run_yolov8n_onnxruntime_cpu_sync(
            config,
            data_dir=Path(data_dir),
            models_dir=Path(models_dir),
            output_dir=Path(output_dir),
            max_images=max_images,
            warmup_iterations=warmup_iterations,
            measurement_iterations=measurement_iterations,
            session_factory=session_factory,
        )
    except RuntimeAdapterError as exc:
        raise BenchmarkError(str(exc)) from exc


def _run_yolov8n_onnxruntime_cpu_sync(
    config: dict[str, Any],
    *,
    data_dir: Path,
    models_dir: Path,
    output_dir: Path,
    max_images: int,
    warmup_iterations: int | None,
    measurement_iterations: int | None,
    session_factory: Callable[[Path], Any] | None,
) -> dict[str, Any]:
    model_config = _model_config(config, "yolov8n")
    artifact_path = expected_artifact_path(models_dir, model_config, "onnx")
    if not artifact_path.exists():
        raise BenchmarkError(
            f"Missing YOLOv8n ONNX artifact: {artifact_path}. "
            "Run prepare-models with --download --export onnx first."
        )

    input_size = int(config["execution"]["image_size"])
    warmups = warmup_iterations if warmup_iterations is not None else int(config["execution"]["warmup_iterations"])
    measurements = (
        measurement_iterations
        if measurement_iterations is not None
        else int(config["execution"]["measurement_iterations"])
    )
    postprocess_config = config.get("postprocess", {})
    confidence_threshold = float(postprocess_config.get("confidence_threshold", 0.25))
    iou_threshold = float(postprocess_config.get("iou_threshold", 0.7))
    max_detections = int(postprocess_config.get("max_detections", 300))

    records = load_coco_image_records(data_dir, max_images=max_images)
    adapter = session_factory(artifact_path) if session_factory else OnnxRuntimeCpuAdapter(artifact_path)

    prepared = []
    predictions = []
    for record in records:
        tensor, info = preprocess_image(record.path, input_size)
        prepared.append((record, tensor, info))

    for index in range(warmups):
        _, tensor, _ = prepared[index % len(prepared)]
        adapter.infer(tensor)

    preprocess_times = []
    inference_times = []
    postprocess_times = []
    total_times = []

    for index in range(measurements):
        record = records[index % len(records)]

        start_total = time.perf_counter()
        start = time.perf_counter()
        tensor, info = preprocess_image(record.path, input_size)
        preprocess_ms = _elapsed_ms(start)

        start = time.perf_counter()
        outputs = adapter.infer(tensor)
        inference_ms = _elapsed_ms(start)

        start = time.perf_counter()
        detections = postprocess_yolo_output(
            outputs,
            info,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )
        postprocess_ms = _elapsed_ms(start)
        total_ms = _elapsed_ms(start_total)

        preprocess_times.append(preprocess_ms)
        inference_times.append(inference_ms)
        postprocess_times.append(postprocess_ms)
        total_times.append(total_ms)

        for detection in detections:
            predictions.append({"image_id": record.image_id, **detection})

    predictions_path = output_dir / "predictions.coco.json"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(predictions, handle, indent=2)
        handle.write("\n")

    row = {
        "model": "yolov8n",
        "runtime": "onnxruntime",
        "device": "cpu",
        "mode": "sync",
        "concurrency": 1,
        "artifact": "onnx",
        "status": "completed",
        "reason": "",
        "AP": "",
        "AP50": "",
        "AP75": "",
        "APs": "",
        "APm": "",
        "APl": "",
        "latency_mean_ms": _round(mean(total_times)),
        "latency_median_ms": _round(median(total_times)),
        "latency_p95_ms": _round(_percentile(total_times, 95)),
        "latency_p99_ms": _round(_percentile(total_times, 99)),
        "throughput_fps": _round(1000.0 / mean(total_times)) if total_times else "",
        "preprocess_mean_ms": _round(mean(preprocess_times)),
        "inference_mean_ms": _round(mean(inference_times)),
        "postprocess_mean_ms": _round(mean(postprocess_times)),
        "images_loaded": len(records),
        "iterations": measurements,
        "detections": len(predictions),
        "predictions_file": str(predictions_path),
    }

    summary = summarize_config(config)
    summary.update({"matrix_rows": 1, "planned_rows": 1, "skipped_rows": 0})
    return {
        "schema_version": 1,
        "run": {
            "kind": "benchmark",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "note": "First vertical slice: YOLOv8n ONNX Runtime CPU sync inference.",
        },
        "summary": summary,
        "results": [row],
    }


def _model_config(config: dict[str, Any], model_id: str) -> dict[str, Any]:
    for model in config["models"]:
        if model["id"] == model_id:
            return model
    raise BenchmarkError(f"Unknown model in config: {model_id}")


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * (percentile / 100.0)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _round(value: float) -> float:
    return round(float(value), 4)
