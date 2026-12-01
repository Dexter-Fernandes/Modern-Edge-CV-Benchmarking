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


_TASKS: dict[str, Task] = {}


def register_task(task: Task) -> None:
    _TASKS[task.name] = task


def get_task(name: str) -> Task:
    if name not in _TASKS:
        from . import detection, open_vocab_detection  # noqa: F401  (register the built-in tasks)

    if name not in _TASKS:
        raise ValueError(f"Unknown task: {name}. Registered tasks: {', '.join(sorted(_TASKS))}")
    return _TASKS[name]
