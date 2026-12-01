from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BenchmarkPath:
    model: str
    runtime: str
    device: str
    mode: str


IMPLEMENTED_MODELS = ("yolov8n", "yolov10n", "yolo26n", "rtdetr-l", "grounding-dino-tiny", "depth-anything-v2-small", "yolov8m")
IMPLEMENTED_RUNTIME_DEVICE_MODES = (
    ("onnxruntime", "cpu", "sync"),
    ("onnxruntime", "cpu", "async"),
    ("onnxruntime", "cuda", "sync"),
    ("onnxruntime", "cuda", "async"),
    ("openvino", "cpu", "sync"),
    ("openvino", "cpu", "async"),
    ("tensorrt", "cuda", "sync"),
    ("tensorrt", "cuda", "async"),
    ("tensorrt_fp16", "cuda", "sync"),
    ("tensorrt_fp16", "cuda", "async"),
    ("openvino_int8", "cpu", "sync"),
    ("openvino_int8", "cpu", "async"),
    ("tensorrt_int8", "cuda", "sync"),
    ("tensorrt_int8", "cuda", "async"),
)

IMPLEMENTED_BENCHMARK_PATHS = set(
    BenchmarkPath(model, runtime, device, mode)
    for model in IMPLEMENTED_MODELS
    for runtime, device, mode in IMPLEMENTED_RUNTIME_DEVICE_MODES
)

IMPLEMENTED_PATHS_MESSAGE = "Implemented benchmark paths: " + ", ".join(
    f"--model {path.model} --runtime {path.runtime} --device {path.device} --mode {path.mode}"
    for path in sorted(
        IMPLEMENTED_BENCHMARK_PATHS,
        key=lambda item: (item.model, item.runtime, item.device, item.mode),
    )
)


def register_models(model_ids: Any, runtime_device_modes: Any) -> None:
    """Task modules declare their implemented (runtime, device, mode) rows for the configured models."""
    IMPLEMENTED_BENCHMARK_PATHS.update(
        BenchmarkPath(model, runtime, device, mode)
        for model in model_ids
        for runtime, device, mode in runtime_device_modes
    )


def benchmark_path_from_selection(selection: Any) -> BenchmarkPath:
    return BenchmarkPath(selection.model, selection.runtime, selection.device, selection.mode)


def benchmark_path_from_row(row: dict[str, Any]) -> BenchmarkPath:
    return BenchmarkPath(row["model"], row["runtime"], row["device"], row["mode"])


def is_implemented_path(path: BenchmarkPath) -> bool:
    return path in IMPLEMENTED_BENCHMARK_PATHS


def implemented_modes(model: str, runtime: str, device: str) -> set[str]:
    return {
        path.mode
        for path in IMPLEMENTED_BENCHMARK_PATHS
        if path.model == model and path.runtime == runtime and path.device == device
    }


def suite_unsupported_reason(row: dict[str, Any]) -> str | None:
    path = benchmark_path_from_row(row)
    if is_implemented_path(path) or implemented_modes(path.model, path.runtime, path.device):
        return None

    if path.device == "cuda":
        return "CUDA/NVIDIA GPU benchmark path is not implemented or hardware is unavailable"

    if path.model not in IMPLEMENTED_MODELS:
        return "benchmark path is not implemented for this model"

    if path.runtime not in {"onnxruntime", "openvino", "openvino_int8", "tensorrt", "tensorrt_fp16", "tensorrt_int8"}:
        return "benchmark path is not implemented for this runtime"

    if path.runtime in {"tensorrt", "tensorrt_fp16", "tensorrt_int8"} and path.device != "cuda":
        return "benchmark path is not implemented for this device"

    if path.device != "cpu":
        return "benchmark path is not implemented for this device"

    return "benchmark path is not implemented"
