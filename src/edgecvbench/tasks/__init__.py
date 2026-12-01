"""Task registry. Each task supplies preprocess/postprocess, an evaluator and metric columns.

New tasks live in their own module and call register_task() at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class Task:
    name: str
    # model_config -> (preprocess(path, size) -> (tensor, info), postprocess(outputs, info, **thresholds))
    model_functions: Callable[[dict[str, Any]], tuple[Callable[..., Any], Callable[..., Any]]]
    # (data_dir, predictions_path, image_ids) -> {metric column: value}
    evaluate: Callable[..., dict[str, float]]
    metric_columns: tuple[str, ...]
    # Implemented (runtime, device, mode) rows for non-detection tasks; registered for every configured model.
    runtime_device_modes: tuple[tuple[str, str, str], ...] = ()
    # (adapter_factory, {stage: artifact path}) -> adapter, for multi-graph models. None = one artifact.
    make_adapter: Callable[..., Any] | None = None
    # Optional overrides for tasks whose data/predictions are not COCO-shaped (e.g. depth on NYU).
    # (data_dir, max_images) -> records with .image_id and .path
    load_records: Callable[..., list[Any]] | None = None
    # (output_dir, predictions) -> predictions file path; predictions are [{"image_id", ...}, ...]
    write_predictions: Callable[..., Path] | None = None


_TASKS: dict[str, Task] = {}


def register_task(task: Task) -> None:
    _TASKS[task.name] = task


def load_task(config: dict[str, Any]) -> Task:
    """The config's task, with its implemented benchmark paths registered for the configured models."""
    from ..support import register_models

    task = get_task(config.get("task", "detection"))
    if task.runtime_device_modes:
        register_models([m["id"] for m in config["models"]], task.runtime_device_modes)
    return task


def get_task(name: str) -> Task:
    if name not in _TASKS:
        from . import depth, detection, open_vocab_detection, promptable_segmentation  # noqa: F401  (register the built-in tasks)

    if name not in _TASKS:
        raise ValueError(f"Unknown task: {name}. Registered tasks: {', '.join(sorted(_TASKS))}")
    return _TASKS[name]
