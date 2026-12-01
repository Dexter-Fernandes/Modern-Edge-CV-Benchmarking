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
    "latency_median_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "throughput_fps",
    "preprocess_mean_ms",
    "inference_mean_ms",
    "postprocess_mean_ms",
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

REPORT_MAX_COLUMNS = [
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "throughput_fps",
]
REPORT_MIN_COLUMNS = [
    "latency_mean_ms",
    "artifact_size_mb",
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
    column_maxima = report_column_extrema(rows, REPORT_MAX_COLUMNS, max)
    column_minima = report_column_extrema(rows, REPORT_MIN_COLUMNS, min)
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
        handle.write(
            "| Model | Runtime | Device | Mode | Concurrency | Status | AP | AP50 | AP75 | APs | APm | APl | Latency mean ms | Throughput FPS | Size MB |\n"
        )
        handle.write("| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            handle.write(
                "| {model} | {runtime} | {device} | {mode} | {concurrency} | {status} | {ap} | {ap50} | {ap75} | {aps} | {apm} | {apl} | {latency} | {throughput} | {size} |\n".format(
                    model=row.get("model", ""),
                    runtime=row.get("runtime", ""),
                    device=row.get("device", ""),
                    mode=row.get("mode", ""),
                    concurrency=row.get("concurrency", ""),
                    status=row.get("status", ""),
                    ap=format_report_value(row, "AP", column_maxima),
                    ap50=format_report_value(row, "AP50", column_maxima),
                    ap75=format_report_value(row, "AP75", column_maxima),
                    aps=format_report_value(row, "APs", column_maxima),
                    apm=format_report_value(row, "APm", column_maxima),
                    apl=format_report_value(row, "APl", column_maxima),
                    latency=format_report_value(row, "latency_mean_ms", column_minima),
                    throughput=format_report_value(row, "throughput_fps", column_maxima),
                    size=format_report_value(row, "artifact_size_mb", column_minima),
                )
            )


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
