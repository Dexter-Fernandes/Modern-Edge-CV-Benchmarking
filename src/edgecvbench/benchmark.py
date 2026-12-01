from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from threading import Lock
from typing import Any, Callable

from .config import summarize_config
from .detection import (
    load_coco_image_records,
    postprocess_rtdetr_output,
    postprocess_yolo_end2end_output,
    postprocess_yolo_output,
    preprocess_image,
    preprocess_rtdetr_image,
)
from .evaluation import EvaluationError, evaluate_coco_predictions
from .metadata import collect_result_versions
from .models import artifact_size_mb, expected_artifact_path
from .runtimes import (
    OnnxRuntimeCpuAdapter,
    OnnxRuntimeCudaAdapter,
    OpenVINOCPUAdapter,
    RuntimeAdapterError,
    TensorRTCudaAdapter,
)
from .support import (
    IMPLEMENTED_PATHS_MESSAGE,
    benchmark_path_from_selection,
    implemented_modes,
    is_implemented_path,
)

ProgressCallback = Callable[[int], None]
PreprocessFunc = Callable[[str | Path, int], tuple[Any, Any]]
PostprocessFunc = Callable[..., list[dict[str, Any]]]


class BenchmarkError(ValueError):
    """Raised when a real benchmark run cannot complete."""


@dataclass(frozen=True)
class BenchmarkSelection:
    model: str
    runtime: str
    device: str
    mode: str
    concurrency: int = 1


@dataclass(frozen=True)
class DetectionRequestResult:
    image_id: int
    detections: list[dict[str, Any]]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float


@dataclass
class AsyncRequestState:
    record: Any
    info: Any
    preprocess_ms: float
    inference_started_at: float
    request_started_at: float


@dataclass(frozen=True)
class RuntimePlan:
    runtime: str
    display_name: str
    device: str
    artifact: str
    adapter_factory: Callable[[Path], Any]
    modes: set[str]
    async_strategy: str = "threaded"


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
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    if max_images < 1:
        raise BenchmarkError("--max-images must be at least 1.")
    if warmup_iterations is not None and warmup_iterations < 0:
        raise BenchmarkError("--warmup-iterations cannot be negative.")
    if measurement_iterations is not None and measurement_iterations < 1:
        raise BenchmarkError("--measurement-iterations must be at least 1.")
    if selection.concurrency < 1:
        raise BenchmarkError("--concurrency must be at least 1.")
    if selection.mode == "sync" and selection.concurrency != 1:
        raise BenchmarkError("Sync mode requires --concurrency 1.")

    path = benchmark_path_from_selection(selection)
    runtime_plan = _runtime_plan(selection)
    supported_modes = implemented_modes(selection.model, selection.runtime, selection.device)
    if runtime_plan is None or (not is_implemented_path(path) and not supported_modes):
        raise BenchmarkError(IMPLEMENTED_PATHS_MESSAGE)
    if selection.mode not in supported_modes:
        supported_modes = ", ".join(sorted(runtime_plan.modes))
        raise BenchmarkError(f"Runtime {selection.runtime} currently supports modes: {supported_modes}")

    try:
        return _run_detection(
            config,
            data_dir=Path(data_dir),
            models_dir=Path(models_dir),
            output_dir=Path(output_dir),
            model_id=selection.model,
            runtime_plan=runtime_plan,
            mode=selection.mode,
            concurrency=selection.concurrency,
            max_images=max_images,
            warmup_iterations=warmup_iterations,
            measurement_iterations=measurement_iterations,
            session_factory=session_factory,
            progress_callback=progress_callback,
        )
    except RuntimeAdapterError as exc:
        raise BenchmarkError(str(exc)) from exc


def _run_detection(
    config: dict[str, Any],
    *,
    data_dir: Path,
    models_dir: Path,
    output_dir: Path,
    model_id: str,
    runtime_plan: RuntimePlan,
    mode: str,
    concurrency: int,
    max_images: int,
    warmup_iterations: int | None,
    measurement_iterations: int | None,
    session_factory: Callable[[Path], Any] | None,
    progress_callback: ProgressCallback | None,
) -> dict[str, Any]:
    model_config = _model_config(config, model_id)
    preprocess_func, postprocess_func = _model_family_functions(model_config)
    artifact_path = expected_artifact_path(models_dir, model_config, runtime_plan.artifact)
    if not artifact_path.exists():
        raise BenchmarkError(
            f"Missing {model_config['display_name']} {runtime_plan.artifact} artifact: {artifact_path}. "
            f"Run prepare-models with --download --export {runtime_plan.artifact} first."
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
    adapter = (
        session_factory(artifact_path)
        if session_factory
        else runtime_plan.adapter_factory(artifact_path)
    )

    for index in range(warmups):
        tensor, _ = preprocess_func(records[index % len(records)].path, input_size)
        adapter.infer(tensor)

    if mode == "sync":
        request_results, wall_time_ms = _run_sync_measurements(
            records,
            adapter=adapter,
            input_size=input_size,
            preprocess_func=preprocess_func,
            postprocess_func=postprocess_func,
            measurements=measurements,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            progress_callback=progress_callback,
        )
    elif runtime_plan.async_strategy == "native":
        request_results, wall_time_ms = _run_native_async_measurements(
            records,
            adapter=adapter,
            input_size=input_size,
            preprocess_func=preprocess_func,
            postprocess_func=postprocess_func,
            measurements=measurements,
            concurrency=concurrency,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            progress_callback=progress_callback,
        )
    else:
        request_results, wall_time_ms = _run_async_measurements(
            records,
            adapter=adapter,
            input_size=input_size,
            preprocess_func=preprocess_func,
            postprocess_func=postprocess_func,
            measurements=measurements,
            concurrency=concurrency,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            progress_callback=progress_callback,
        )

    preprocess_times = [result.preprocess_ms for result in request_results]
    inference_times = [result.inference_ms for result in request_results]
    postprocess_times = [result.postprocess_ms for result in request_results]
    total_times = [result.total_ms for result in request_results]

    evaluation_results = _first_result_per_image(request_results)
    predictions = []
    for result in evaluation_results:
        for detection in result.detections:
            predictions.append({"image_id": result.image_id, **detection})
    evaluation_image_ids = [result.image_id for result in evaluation_results]

    predictions_path = output_dir / "predictions.coco.json"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(predictions, handle, indent=2)
        handle.write("\n")

    try:
        metrics = evaluate_coco_predictions(
            data_dir,
            predictions_path,
            image_ids=evaluation_image_ids,
        )
    except EvaluationError as exc:
        raise BenchmarkError(str(exc)) from exc

    row = {
        "model": model_id,
        "runtime": runtime_plan.runtime,
        "device": runtime_plan.device,
        "mode": mode,
        "concurrency": concurrency,
        "artifact": runtime_plan.artifact,
        "artifact_size_mb": artifact_size_mb(artifact_path),
        "status": "completed",
        "reason": "",
        "AP": metrics["AP"],
        "AP50": metrics["AP50"],
        "AP75": metrics["AP75"],
        "APs": metrics["APs"],
        "APm": metrics["APm"],
        "APl": metrics["APl"],
        "latency_mean_ms": _round(mean(total_times)),
        "latency_median_ms": _round(median(total_times)),
        "latency_p95_ms": _round(_percentile(total_times, 95)),
        "latency_p99_ms": _round(_percentile(total_times, 99)),
        "throughput_fps": _round((measurements * 1000.0) / wall_time_ms) if wall_time_ms > 0 else "",
        "preprocess_mean_ms": _round(mean(preprocess_times)),
        "inference_mean_ms": _round(mean(inference_times)),
        "postprocess_mean_ms": _round(mean(postprocess_times)),
        "images_loaded": len(records),
        "evaluation_images": len(evaluation_image_ids),
        "iterations": measurements,
        "detections": len(predictions),
        "predictions_file": str(predictions_path),
    }
    row.update(collect_result_versions(runtime_plan.runtime))

    summary = summarize_config(config)
    summary.update({"matrix_rows": 1, "planned_rows": 1, "skipped_rows": 0})
    return {
        "schema_version": 1,
        "run": {
            "kind": "benchmark",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "note": (
                f"{model_config['display_name']} {runtime_plan.display_name} "
                f"{runtime_plan.device.upper()} {mode} inference"
                f" at concurrency {concurrency}."
            ),
        },
        "summary": summary,
        "results": [row],
    }


def _first_result_per_image(
    request_results: list[DetectionRequestResult],
) -> list[DetectionRequestResult]:
    selected = []
    seen = set()
    for result in request_results:
        if result.image_id in seen:
            continue
        selected.append(result)
        seen.add(result.image_id)
    return selected


def _runtime_plan(selection: BenchmarkSelection) -> RuntimePlan | None:
    if selection.runtime == "onnxruntime":
        adapter_factory = OnnxRuntimeCudaAdapter if selection.device == "cuda" else OnnxRuntimeCpuAdapter
        return RuntimePlan(
            runtime="onnxruntime",
            display_name="ONNX Runtime",
            device=selection.device,
            artifact="onnx",
            adapter_factory=adapter_factory,
            modes=implemented_modes(selection.model, selection.runtime, selection.device),
            async_strategy="threaded",
        )
    if selection.runtime == "openvino":
        return RuntimePlan(
            runtime="openvino",
            display_name="OpenVINO",
            device=selection.device,
            artifact="openvino",
            adapter_factory=OpenVINOCPUAdapter,
            modes=implemented_modes(selection.model, selection.runtime, selection.device),
            async_strategy="native",
        )
    if selection.runtime in {"tensorrt", "tensorrt_fp16"}:
        fp16 = selection.runtime == "tensorrt_fp16"
        return RuntimePlan(
            runtime=selection.runtime,
            display_name="TensorRT FP16" if fp16 else "TensorRT",
            device=selection.device,
            artifact=selection.runtime,
            adapter_factory=TensorRTCudaAdapter,
            modes=implemented_modes(selection.model, selection.runtime, selection.device),
            async_strategy="threaded",
        )
    return None


def _run_sync_measurements(
    records: list[Any],
    *,
    adapter: Any,
    input_size: int,
    preprocess_func: PreprocessFunc,
    postprocess_func: PostprocessFunc,
    measurements: int,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[DetectionRequestResult], float]:
    request_results = []
    start_wall = time.perf_counter()
    for index in range(measurements):
        request_results.append(
            _run_detection_request(
                records[index % len(records)],
                adapter=adapter,
                input_size=input_size,
                preprocess_func=preprocess_func,
                postprocess_func=postprocess_func,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                max_detections=max_detections,
            )
        )
        if progress_callback is not None:
            progress_callback(1)
    return request_results, _elapsed_ms(start_wall)


def _run_async_measurements(
    records: list[Any],
    *,
    adapter: Any,
    input_size: int,
    preprocess_func: PreprocessFunc,
    postprocess_func: PostprocessFunc,
    measurements: int,
    concurrency: int,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[DetectionRequestResult], float]:
    request_results = []
    next_index = 0
    pending: set[Future[DetectionRequestResult]] = set()

    def submit_next(executor: ThreadPoolExecutor) -> None:
        nonlocal next_index
        record = records[next_index % len(records)]
        pending.add(
            executor.submit(
                _run_detection_request,
                record,
                adapter=adapter,
                input_size=input_size,
                preprocess_func=preprocess_func,
                postprocess_func=postprocess_func,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                max_detections=max_detections,
            )
        )
        next_index += 1

    start_wall = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        while next_index < measurements and len(pending) < concurrency:
            submit_next(executor)

        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                request_results.append(future.result())
            if progress_callback is not None:
                progress_callback(len(completed))

            while next_index < measurements and len(pending) < concurrency:
                submit_next(executor)

    return request_results, _elapsed_ms(start_wall)


def _run_native_async_measurements(
    records: list[Any],
    *,
    adapter: Any,
    input_size: int,
    preprocess_func: PreprocessFunc,
    postprocess_func: PostprocessFunc,
    measurements: int,
    concurrency: int,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[DetectionRequestResult], float]:
    request_results = []
    callback_errors = []
    lock = Lock()

    def make_requests() -> Any:
        for index in range(measurements):
            record = records[index % len(records)]
            request_started_at = time.perf_counter()

            start = time.perf_counter()
            tensor, info = preprocess_func(record.path, input_size)
            preprocess_ms = _elapsed_ms(start)

            state = AsyncRequestState(
                record=record,
                info=info,
                preprocess_ms=preprocess_ms,
                inference_started_at=time.perf_counter(),
                request_started_at=request_started_at,
            )
            yield tensor, state

    def handle_complete(state: AsyncRequestState, outputs: list[Any]) -> None:
        try:
            inference_ms = _elapsed_ms(state.inference_started_at)

            start = time.perf_counter()
            detections = postprocess_func(
                outputs,
                state.info,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                max_detections=max_detections,
            )
            postprocess_ms = _elapsed_ms(start)
            total_ms = _elapsed_ms(state.request_started_at)

            result = DetectionRequestResult(
                image_id=state.record.image_id,
                detections=detections,
                preprocess_ms=state.preprocess_ms,
                inference_ms=inference_ms,
                postprocess_ms=postprocess_ms,
                total_ms=total_ms,
            )
            with lock:
                request_results.append(result)
            if progress_callback is not None:
                progress_callback(1)
        except Exception as exc:  # pragma: no cover - defensive callback boundary
            with lock:
                callback_errors.append(exc)

    start_wall = time.perf_counter()
    adapter.infer_async(make_requests(), jobs=concurrency, callback=handle_complete)
    wall_time_ms = _elapsed_ms(start_wall)

    if callback_errors:
        raise BenchmarkError(f"Async inference callback failed: {callback_errors[0]}")
    if len(request_results) != measurements:
        raise BenchmarkError(
            f"Async inference completed {len(request_results)} of {measurements} requests."
        )
    return request_results, wall_time_ms


def _run_detection_request(
    record: Any,
    *,
    adapter: Any,
    input_size: int,
    preprocess_func: PreprocessFunc,
    postprocess_func: PostprocessFunc,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> DetectionRequestResult:
    start_total = time.perf_counter()
    start = time.perf_counter()
    tensor, info = preprocess_func(record.path, input_size)
    preprocess_ms = _elapsed_ms(start)

    start = time.perf_counter()
    outputs = adapter.infer(tensor)
    inference_ms = _elapsed_ms(start)

    start = time.perf_counter()
    detections = postprocess_func(
        outputs,
        info,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        max_detections=max_detections,
    )
    postprocess_ms = _elapsed_ms(start)
    total_ms = _elapsed_ms(start_total)

    return DetectionRequestResult(
        image_id=record.image_id,
        detections=detections,
        preprocess_ms=preprocess_ms,
        inference_ms=inference_ms,
        postprocess_ms=postprocess_ms,
        total_ms=total_ms,
    )


def _model_config(config: dict[str, Any], model_id: str) -> dict[str, Any]:
    for model in config["models"]:
        if model["id"] == model_id:
            return model
    raise BenchmarkError(f"Unknown model in config: {model_id}")


def _model_family_functions(model_config: dict[str, Any]) -> tuple[PreprocessFunc, PostprocessFunc]:
    family = model_config.get("family", "yolo")
    if family == "yolo":
        if model_config.get("head") == "end2end":
            return preprocess_image, postprocess_yolo_end2end_output
        return preprocess_image, postprocess_yolo_output
    if family == "transformer_detector":
        return preprocess_rtdetr_image, postprocess_rtdetr_output
    raise BenchmarkError(f"Unsupported model family for {model_config['id']}: {family}")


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
