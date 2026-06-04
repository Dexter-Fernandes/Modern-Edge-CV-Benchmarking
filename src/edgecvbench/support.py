from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BenchmarkPath:
    model: str
    runtime: str
    device: str
    mode: str


IMPLEMENTED_BENCHMARK_PATHS = frozenset(
    {
        BenchmarkPath("yolov8n", "onnxruntime", "cpu", "sync"),
        BenchmarkPath("yolov8n", "onnxruntime", "cpu", "async"),
        BenchmarkPath("yolov8n", "onnxruntime", "cuda", "sync"),
        BenchmarkPath("yolov8n", "onnxruntime", "cuda", "async"),
        BenchmarkPath("yolov8n", "openvino", "cpu", "sync"),
        BenchmarkPath("yolov8n", "openvino", "cpu", "async"),
        BenchmarkPath("yolov8n", "tensorrt", "cuda", "sync"),
        BenchmarkPath("yolov8n", "tensorrt", "cuda", "async"),
    }
)

IMPLEMENTED_PATHS_MESSAGE = (
    "Implemented benchmark paths: "
    "--model yolov8n --runtime onnxruntime --device cpu --mode sync, "
    "--model yolov8n --runtime onnxruntime --device cpu --mode async, "
    "--model yolov8n --runtime onnxruntime --device cuda --mode sync, "
    "--model yolov8n --runtime onnxruntime --device cuda --mode async, "
    "--model yolov8n --runtime openvino --device cpu --mode sync, "
    "--model yolov8n --runtime openvino --device cpu --mode async, "
    "--model yolov8n --runtime tensorrt --device cuda --mode sync, "
    "or --model yolov8n --runtime tensorrt --device cuda --mode async"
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

    if path.model != "yolov8n":
        return "benchmark path is not implemented for this model"

    if path.runtime not in {"onnxruntime", "openvino", "tensorrt"}:
        return "benchmark path is not implemented for this runtime"

    if path.runtime == "tensorrt" and path.device != "cuda":
        return "benchmark path is not implemented for this device"

    if path.device != "cpu":
        return "benchmark path is not implemented for this device"

    return "benchmark path is not implemented"
