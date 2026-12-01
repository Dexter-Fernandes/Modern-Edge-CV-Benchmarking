from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable

RESULT_FIELDS = [
    "task",
    "model",
    "runtime",
    "device",
    "mode",
    "concurrency",
    "artifact",
    "artifact_size_mb",
    "params_m",
    "status",
    "reason",
    "accuracy_pass",
    "timing_pass",
    "evaluation_confidence_threshold",
    "deployment_confidence_threshold",
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "latency_mean_ms",
    "latency_mean_ms_stdev",
    "repeats",
    "latency_median_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "throughput_fps",
    "preprocess_mean_ms",
    "inference_mean_ms",
    "postprocess_mean_ms",
    "power_mean_w",
    "energy_j_per_frame",
    "power_source",
    "governor_start",
    "governor_end",
    "cpu_temp_start_c",
    "cpu_temp_end_c",
    "images_loaded",
    "evaluation_images",
    "iterations",
    "detections",
    "predictions_file",
    "python_version",
    "runtime_version",
    "numpy_version",
    "opencv_version",
    "pycocotools_version",
    "ultralytics_version",
]

# (header, row key, "max" / "min" = bold the best value, None = text column)
_ID_COLUMNS = [
    ("Model", "model", None),
    ("Runtime", "runtime", None),
    ("Device", "device", None),
    ("Mode", "mode", None),
    ("Concurrency", "concurrency", "num"),
    ("Status", "status", None),
]
DETECTION_REPORT_COLUMNS = _ID_COLUMNS + [
    (h, k, "max") for h, k in [("AP", "AP"), ("AP50", "AP50"), ("AP75", "AP75"), ("APs", "APs"), ("APm", "APm"), ("APl", "APl")]
] + [
    ("Latency mean ms", "latency_mean_ms", "min"),
    ("Throughput FPS", "throughput_fps", "max"),
    ("Size MB", "artifact_size_mb", "min"),
    ("Params M", "params_m", "min"),
]
SEGMENTATION_REPORT_COLUMNS = _ID_COLUMNS + [
    ("mIoU", "mIoU", "max"),
    ("mIoU small", "mIoU_small", "max"),
    ("mIoU medium", "mIoU_medium", "max"),
    ("mIoU large", "mIoU_large", "max"),
    ("Encoder ms/image", "encoder_mean_ms", "min"),
    ("Decoder ms/box", "decoder_mean_ms", "min"),
    ("End-to-end ms/image", "e2e_mean_ms", "min"),
    ("Size MB", "artifact_size_mb", "min"),
    ("Params M", "params_m", "min"),
]


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    extra_fields = sorted({key for row in rows for key in row if key not in RESULT_FIELDS})
    fieldnames = RESULT_FIELDS + extra_fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(path: Path, results: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    summary = results.get("summary", {})
    run = results.get("run", {})
    columns = SEGMENTATION_REPORT_COLUMNS if any("mIoU" in row for row in rows) else DETECTION_REPORT_COLUMNS
    column_maxima = report_column_extrema(rows, [k for _, k, best in columns if best == "max"], max)
    column_minima = report_column_extrema(rows, [k for _, k, best in columns if best == "min"], min)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Edge CV Benchmark Report\n\n")
        handle.write("This report was generated from benchmark results JSON.\n\n")
        if run.get("kind") == "dry_run":
            handle.write("> Dry run only: no inference, accuracy, or latency metrics were measured.\n\n")
        handle.write("## Summary\n\n")
        handle.write(f"- Models: {summary.get('model_count', 'unknown')}\n")
        handle.write(f"- Runtimes: {summary.get('runtime_count', 'unknown')}\n")
        handle.write(f"- Matrix rows: {summary.get('matrix_rows', len(rows))}\n")
        handle.write(f"- Planned rows: {summary.get('planned_rows', 'unknown')}\n")
        handle.write(f"- Completed rows: {summary.get('completed_rows', 'unknown')}\n")
        handle.write(f"- Skipped rows: {summary.get('skipped_rows', 'unknown')}\n")
        handle.write(f"- Failed rows: {summary.get('failed_rows', 'unknown')}\n\n")
        handle.write("## Results\n\n")
        handle.write("| " + " | ".join(header for header, _, _ in columns) + " |\n")
        handle.write("| " + " | ".join("---:" if best else "---" for _, _, best in columns) + " |\n")
        for row in rows:
            cells = [
                format_report_value(row, key, {"max": column_maxima, "min": column_minima}.get(best, {}))
                if best
                else str(row.get(key, ""))
                for _, key, best in columns
            ]
            handle.write("| " + " | ".join(cells) + " |\n")


def report_column_extrema(
    rows: list[dict[str, Any]],
    columns: list[str],
    selector: Callable[[list[float]], float],
) -> dict[str, float]:
    extrema = {}
    for column in columns:
        values = [numeric_value(row.get(column)) for row in rows]
        numeric_values = [value for value in values if value is not None]
        if numeric_values and len(set(numeric_values)) > 1:
            extrema[column] = selector(numeric_values)
    return extrema


def format_report_value(
    row: dict[str, Any],
    column: str,
    column_extrema: dict[str, float],
) -> str:
    value = row.get(column, "")
    if value == "":
        return ""

    rendered = str(value)
    parsed_value = numeric_value(value)
    best_value = column_extrema.get(column)
    if parsed_value is not None and best_value is not None and parsed_value == best_value:
        return f"**{rendered}**"
    return rendered


def numeric_value(value: Any) -> float | None:
    if value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
