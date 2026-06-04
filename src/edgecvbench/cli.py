from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .benchmark import BenchmarkError, BenchmarkSelection, run_benchmark
from .config import ConfigError, expand_benchmark_matrix, load_config, summarize_config
from .data import DatasetError, prepare_dataset
from .metadata import collect_system_metadata
from .models import EXPORT_FORMATS, ModelError, expected_artifact_path, prepare_models

DEFAULT_MODEL = "yolov8n"
DEFAULT_RUNTIME = "onnxruntime"
DEFAULT_DEVICE = "cpu"
DEFAULT_MODE = "sync"

RESULT_FIELDS = [
    "model",
    "runtime",
    "device",
    "mode",
    "concurrency",
    "artifact",
    "status",
    "reason",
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
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edgecvbench",
        description="Docker-first edge CV benchmark runner.",
    )
    parser.add_argument("--version", action="store_true", help="Show package version and exit.")

    subparsers = parser.add_subparsers(dest="command")

    inspect_config = subparsers.add_parser("inspect-config", help="Validate and summarize a config.")
    inspect_config.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    inspect_config.set_defaults(func=cmd_inspect_config)

    prepare_data = subparsers.add_parser("prepare-data", help="Prepare or validate benchmark data.")
    prepare_data.add_argument("--dataset", default="coco2017", help="Dataset identifier.")
    prepare_data.add_argument("--data-dir", required=True, help="Mounted dataset cache directory.")
    prepare_data.add_argument(
        "--download",
        action="store_true",
        help="Download missing dataset archives before validating the layout.",
    )
    prepare_data.add_argument(
        "--force",
        action="store_true",
        help="Redownload dataset archives when used with --download.",
    )
    prepare_data.add_argument(
        "--strict",
        action="store_true",
        help="Fail if the dataset layout is not ready after preparation.",
    )
    prepare_data.set_defaults(func=cmd_prepare_data)

    prepare_models = subparsers.add_parser("prepare-models", help="Prepare model cache metadata.")
    prepare_models.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    prepare_models.add_argument("--models-dir", required=True, help="Mounted model cache directory.")
    prepare_models.add_argument(
        "--model",
        action="append",
        help="Model id to prepare. Repeat for multiple models. Defaults to all configured models.",
    )
    prepare_models.add_argument(
        "--download",
        action="store_true",
        help="Download missing source weights before validating the model cache.",
    )
    prepare_models.add_argument(
        "--export",
        nargs="+",
        choices=[*EXPORT_FORMATS, "all"],
        help="Export model artifacts for the requested format(s).",
    )
    prepare_models.add_argument(
        "--force",
        action="store_true",
        help="Redownload weights or overwrite exported artifacts.",
    )
    prepare_models.add_argument(
        "--strict",
        action="store_true",
        help="Fail if weights or configured export artifacts are missing.",
    )
    prepare_models.set_defaults(func=cmd_prepare_models)

    benchmark = subparsers.add_parser("benchmark", help="Run or dry-run a benchmark matrix.")
    benchmark.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    benchmark.add_argument("--data-dir", required=True, help="Mounted dataset cache directory.")
    benchmark.add_argument("--models-dir", required=True, help="Mounted model cache directory.")
    benchmark.add_argument(
        "--output-dir",
        help="Benchmark output directory. Overrides automatic run directory allocation.",
    )
    benchmark.add_argument(
        "--outputs-root",
        default="outputs",
        help="Root directory for automatically allocated benchmark run directories.",
    )
    benchmark.add_argument("--model", help="Model id to benchmark, such as yolov8n.")
    benchmark.add_argument("--runtime", help="Runtime id to benchmark, such as onnxruntime.")
    benchmark.add_argument("--device", help="Device id to benchmark, such as cpu.")
    benchmark.add_argument("--mode", help="Execution mode to benchmark, such as sync.")
    benchmark.add_argument(
        "--concurrency",
        type=int,
        help="Async request concurrency. Sync mode requires concurrency 1.",
    )
    benchmark.add_argument(
        "--max-images",
        type=int,
        default=10,
        help="Maximum number of COCO images to load for the current benchmark run.",
    )
    benchmark.add_argument(
        "--warmup-iterations",
        type=int,
        help="Override warmup iterations from the config.",
    )
    benchmark.add_argument(
        "--measurement-iterations",
        type=int,
        help="Override measurement iterations from the config.",
    )
    benchmark.add_argument(
        "--dry-run",
        action="store_true",
        help="Write results.json and system.json without running inference.",
    )
    benchmark.set_defaults(func=cmd_benchmark)

    suite = subparsers.add_parser(
        "benchmark-suite",
        help="Run supported benchmark matrix rows sequentially.",
    )
    suite.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    suite.add_argument("--data-dir", required=True, help="Mounted dataset cache directory.")
    suite.add_argument("--models-dir", required=True, help="Mounted model cache directory.")
    suite.add_argument(
        "--output-dir",
        help="Suite output directory. Overrides automatic suite directory allocation.",
    )
    suite.add_argument(
        "--outputs-root",
        default="outputs",
        help="Root directory for benchmark run and suite output directories.",
    )
    suite.add_argument("--model", help="Model id to benchmark, such as yolov8n.")
    suite.add_argument("--runtime", help="Runtime id to benchmark, such as onnxruntime.")
    suite.add_argument("--device", help="Device id to benchmark, such as cpu.")
    suite.add_argument("--mode", help="Execution mode to benchmark, such as sync.")
    suite.add_argument(
        "--concurrency",
        type=int,
        help="Async request concurrency. Sync mode requires concurrency 1.",
    )
    suite.add_argument(
        "--max-images",
        type=int,
        default=10,
        help="Maximum number of COCO images to load for each runnable suite row.",
    )
    suite.add_argument(
        "--warmup-iterations",
        type=int,
        help="Override warmup iterations from the config.",
    )
    suite.add_argument(
        "--measurement-iterations",
        type=int,
        help="Override measurement iterations from the config.",
    )
    suite.add_argument(
        "--dry-run",
        action="store_true",
        help="Write suite results without running inference.",
    )
    suite.set_defaults(func=cmd_benchmark_suite)

    report = subparsers.add_parser("report", help="Generate CSV and Markdown reports from results JSON.")
    report.add_argument("--results", required=True, help="Path to benchmark results JSON.")
    report.add_argument("--output-dir", help="Report output directory. Defaults to results parent.")
    report.set_defaults(func=cmd_report)

    return parser


def cmd_inspect_config(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    _print_json(summarize_config(config))
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    manifest = prepare_dataset(
        args.dataset,
        data_dir,
        download=args.download,
        force=args.force,
        strict=args.strict,
    )
    _write_json(data_dir / "dataset_manifest.json", manifest)
    print(f"Dataset status: {manifest['status']}")
    if manifest["missing"]:
        print("Missing or incomplete:")
        for item in manifest["missing"]:
            print(f"- {item}")
    for warning in manifest["warnings"]:
        print(f"Warning: {warning}")
    print(f"Wrote dataset manifest: {data_dir / 'dataset_manifest.json'}")
    return 0


def cmd_prepare_models(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    models_dir = Path(args.models_dir)
    manifest = prepare_models(
        config,
        models_dir,
        model_ids=args.model,
        download=args.download,
        export_formats=args.export,
        force=args.force,
        strict=args.strict,
    )
    _write_json(models_dir / "model_manifest.json", manifest)
    print(f"Model cache status: {manifest['status']}")
    if manifest["missing"]:
        print("Missing weights or artifacts:")
        for item in manifest["missing"]:
            print(f"- {item}")
    print(f"Wrote model manifest: {models_dir / 'model_manifest.json'}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    selection = _benchmark_selection(args)
    output_dir = _resolve_output_dir(args, selection)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.dry_run:
        results = run_benchmark(
            config,
            data_dir=args.data_dir,
            models_dir=args.models_dir,
            output_dir=output_dir,
            selection=selection,
            max_images=args.max_images,
            warmup_iterations=args.warmup_iterations,
            measurement_iterations=args.measurement_iterations,
        )
        _write_json(output_dir / "results.json", results)
        _write_json(output_dir / "system.json", collect_system_metadata())
        print(f"Wrote benchmark results: {output_dir / 'results.json'}")
        print(f"Wrote system metadata: {output_dir / 'system.json'}")
        return 0

    results = _build_dry_run_results(config, args, output_dir)
    _write_json(output_dir / "results.json", results)
    _write_json(output_dir / "system.json", collect_system_metadata())
    print(f"Wrote dry-run results: {output_dir / 'results.json'}")
    print(f"Wrote system metadata: {output_dir / 'system.json'}")
    return 0


def cmd_benchmark_suite(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    suite_dir = Path(args.output_dir) if args.output_dir else _next_suite_dir(Path(args.outputs_root))
    suite_dir.mkdir(parents=True, exist_ok=True)
    outputs_root = Path(args.outputs_root)
    outputs_root.mkdir(parents=True, exist_ok=True)

    rows = _filter_matrix(expand_benchmark_matrix(config), args)
    results_rows = []
    run_outputs = []
    reserved_run_dirs: set[Path] = set()

    for row in rows:
        result_row = _suite_preflight_row(config, args, row)
        if result_row is not None:
            results_rows.append(result_row)
            continue

        selection = _selection_from_row(row)
        output_dir = _next_suite_run_dir(outputs_root, selection, reserved_run_dirs)
        reserved_run_dirs.add(output_dir)

        if args.dry_run:
            dry_row = _with_empty_metrics(row)
            dry_row["status"] = "planned"
            dry_row["reason"] = "dry run"
            dry_row["run_output_dir"] = str(output_dir)
            results_rows.append(dry_row)
            run_outputs.append(str(output_dir))
            continue

        try:
            run_results = run_benchmark(
                config,
                data_dir=args.data_dir,
                models_dir=args.models_dir,
                output_dir=output_dir,
                selection=selection,
                max_images=args.max_images,
                warmup_iterations=args.warmup_iterations,
                measurement_iterations=args.measurement_iterations,
            )
        except BenchmarkError as exc:
            failed_row = _with_empty_metrics(row)
            failed_row["status"] = "failed"
            failed_row["reason"] = str(exc)
            failed_row["run_output_dir"] = str(output_dir)
            results_rows.append(failed_row)
            continue

        _write_json(output_dir / "results.json", run_results)
        _write_json(output_dir / "system.json", collect_system_metadata())
        run_row = run_results["results"][0]
        run_row["run_output_dir"] = str(output_dir)
        results_rows.append(run_row)
        run_outputs.append(str(output_dir))

    suite_results = {
        "schema_version": 1,
        "run": {
            "kind": "benchmark_suite",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": str(args.config),
            "data_dir": str(args.data_dir),
            "models_dir": str(args.models_dir),
            "output_dir": str(suite_dir),
            "outputs_root": str(outputs_root),
            "run_output_dirs": run_outputs,
            "note": "Sequential benchmark suite. Unavailable or unsupported rows are recorded as skipped.",
        },
        "summary": _summarize_rows(config, results_rows),
        "results": results_rows,
    }
    _write_json(suite_dir / "results.json", suite_results)
    _write_json(suite_dir / "system.json", collect_system_metadata())
    _write_csv(suite_dir / "results.csv", results_rows)
    _write_markdown(suite_dir / "report.md", suite_results, results_rows)
    print(f"Wrote suite results: {suite_dir / 'results.json'}")
    print(f"Wrote suite report artifacts to: {suite_dir}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Results file does not exist: {results_path}", file=sys.stderr)
        return 2

    with results_path.open("r", encoding="utf-8") as handle:
        results = json.load(handle)

    rows = results.get("results", [])
    if not isinstance(rows, list):
        print("Expected results JSON to contain a list at key 'results'.", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir) if args.output_dir else results_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "results.csv", rows)
    _write_markdown(output_dir / "report.md", results, rows)
    print(f"Wrote report artifacts to: {output_dir}")
    return 0


def _build_dry_run_results(
    config: dict[str, Any],
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    rows = [_with_empty_metrics(row) for row in _filter_matrix(expand_benchmark_matrix(config), args)]
    return {
        "schema_version": 1,
        "run": {
            "kind": "dry_run",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": str(args.config),
            "data_dir": str(args.data_dir),
            "models_dir": str(args.models_dir),
            "output_dir": str(output_dir),
            "note": "No inference was executed and no accuracy or latency metrics were measured.",
        },
        "summary": _summarize_rows(config, rows),
        "results": rows,
    }


def _with_empty_metrics(row: dict[str, Any]) -> dict[str, Any]:
    result_row = {field: "" for field in RESULT_FIELDS}
    result_row.update(row)
    return result_row


def _suite_preflight_row(
    config: dict[str, Any],
    args: argparse.Namespace,
    row: dict[str, Any],
) -> dict[str, Any] | None:
    if row["status"] == "skipped":
        return _skipped_suite_row(row, row["reason"])

    model = _model_config(config, row["model"])
    if model is None:
        return _skipped_suite_row(row, "model is not present in config")

    if row["device"] == "cuda":
        return _skipped_suite_row(
            row,
            "CUDA/NVIDIA GPU benchmark path is not implemented or hardware is unavailable",
        )

    if row["model"] != "yolov8n":
        return _skipped_suite_row(row, "benchmark path is not implemented for this model")

    if row["runtime"] not in {"onnxruntime", "openvino"}:
        return _skipped_suite_row(row, "benchmark path is not implemented for this runtime")

    if row["device"] != "cpu":
        return _skipped_suite_row(row, "benchmark path is not implemented for this device")

    artifact_path = expected_artifact_path(args.models_dir, model, row["artifact"])
    if not artifact_path.exists():
        return _skipped_suite_row(
            row,
            f"missing artifact: {artifact_path}; run prepare-models --model {row['model']} --export {row['artifact']}",
        )

    return None


def _skipped_suite_row(row: dict[str, Any], reason: str) -> dict[str, Any]:
    result_row = _with_empty_metrics(row)
    result_row["status"] = "skipped"
    result_row["reason"] = reason
    return result_row


def _selection_from_row(row: dict[str, Any]) -> BenchmarkSelection:
    return BenchmarkSelection(
        model=row["model"],
        runtime=row["runtime"],
        device=row["device"],
        mode=row["mode"],
        concurrency=int(row["concurrency"]),
    )


def _benchmark_selection(args: argparse.Namespace) -> BenchmarkSelection:
    return BenchmarkSelection(
        model=args.model or DEFAULT_MODEL,
        runtime=args.runtime or DEFAULT_RUNTIME,
        device=args.device or DEFAULT_DEVICE,
        mode=args.mode or DEFAULT_MODE,
        concurrency=1 if args.concurrency is None else args.concurrency,
    )


def _resolve_output_dir(args: argparse.Namespace, selection: BenchmarkSelection) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    return _next_run_dir(Path(args.outputs_root), selection)


def _next_run_dir(outputs_root: Path, selection: BenchmarkSelection) -> Path:
    prefix = f"{selection.model}-{selection.runtime}-{selection.device}-run-"
    latest = 0
    if outputs_root.exists():
        for child in outputs_root.iterdir():
            if not child.is_dir() or not child.name.startswith(prefix):
                continue
            suffix = child.name[len(prefix) :]
            if suffix.isdigit():
                latest = max(latest, int(suffix))
    return outputs_root / f"{prefix}{latest + 1:03d}"


def _next_suite_run_dir(
    outputs_root: Path,
    selection: BenchmarkSelection,
    reserved_run_dirs: set[Path],
) -> Path:
    candidate = _next_run_dir(outputs_root, selection)
    prefix = f"{selection.model}-{selection.runtime}-{selection.device}-run-"
    while candidate in reserved_run_dirs:
        suffix = candidate.name[len(prefix) :]
        candidate = outputs_root / f"{prefix}{int(suffix) + 1:03d}"
    return candidate


def _next_suite_dir(outputs_root: Path) -> Path:
    prefix = "suite-run-"
    latest = 0
    if outputs_root.exists():
        for child in outputs_root.iterdir():
            if not child.is_dir() or not child.name.startswith(prefix):
                continue
            suffix = child.name[len(prefix) :]
            if suffix.isdigit():
                latest = max(latest, int(suffix))
    return outputs_root / f"{prefix}{latest + 1:03d}"


def _filter_matrix(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    filters = {
        "model": args.model,
        "runtime": args.runtime,
        "device": args.device,
        "mode": args.mode,
        "concurrency": args.concurrency,
    }
    filtered = rows
    for key, value in filters.items():
        if value is not None:
            filtered = [row for row in filtered if row[key] == value]
    return filtered


def _summarize_rows(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = summarize_config(config)
    summary.update(
        {
            "matrix_rows": len(rows),
            "planned_rows": sum(row["status"] == "planned" for row in rows),
            "completed_rows": sum(row["status"] == "completed" for row in rows),
            "skipped_rows": sum(row["status"] == "skipped" for row in rows),
            "failed_rows": sum(row["status"] == "failed" for row in rows),
        }
    )
    return summary


def _model_config(config: dict[str, Any], model_id: str) -> dict[str, Any] | None:
    for model in config["models"]:
        if model["id"] == model_id:
            return model
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        from . import __version__

        print(__version__)
        return 0

    if not hasattr(args, "func"):
        parser.print_help()
        return 0

    try:
        return args.func(args)
    except (BenchmarkError, ConfigError, DatasetError, ModelError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    extra_fields = sorted({key for row in rows for key in row if key not in RESULT_FIELDS})
    fieldnames = RESULT_FIELDS + extra_fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, results: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    summary = results.get("summary", {})
    run = results.get("run", {})
    column_maxima = _report_column_extrema(rows, REPORT_MAX_COLUMNS, max)
    column_minima = _report_column_extrema(rows, REPORT_MIN_COLUMNS, min)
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
            "| Model | Runtime | Device | Mode | Concurrency | Status | AP | AP50 | AP75 | APs | APm | APl | Latency mean ms | Throughput FPS |\n"
        )
        handle.write("| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            handle.write(
                "| {model} | {runtime} | {device} | {mode} | {concurrency} | {status} | {ap} | {ap50} | {ap75} | {aps} | {apm} | {apl} | {latency} | {throughput} |\n".format(
                    model=row.get("model", ""),
                    runtime=row.get("runtime", ""),
                    device=row.get("device", ""),
                    mode=row.get("mode", ""),
                    concurrency=row.get("concurrency", ""),
                    status=row.get("status", ""),
                    ap=_format_report_value(row, "AP", column_maxima),
                    ap50=_format_report_value(row, "AP50", column_maxima),
                    ap75=_format_report_value(row, "AP75", column_maxima),
                    aps=_format_report_value(row, "APs", column_maxima),
                    apm=_format_report_value(row, "APm", column_maxima),
                    apl=_format_report_value(row, "APl", column_maxima),
                    latency=_format_report_value(row, "latency_mean_ms", column_minima),
                    throughput=_format_report_value(row, "throughput_fps", column_maxima),
                )
            )


def _report_column_extrema(
    rows: list[dict[str, Any]],
    columns: list[str],
    selector: Any,
) -> dict[str, float]:
    extrema = {}
    for column in columns:
        values = [_numeric_value(row.get(column)) for row in rows]
        numeric_values = [value for value in values if value is not None]
        if numeric_values and len(set(numeric_values)) > 1:
            extrema[column] = selector(numeric_values)
    return extrema


def _format_report_value(
    row: dict[str, Any],
    column: str,
    column_maxima: dict[str, float],
) -> str:
    value = row.get(column, "")
    if value == "":
        return ""

    rendered = str(value)
    numeric_value = _numeric_value(value)
    maximum = column_maxima.get(column)
    if numeric_value is not None and maximum is not None and numeric_value == maximum:
        return f"**{rendered}**"
    return rendered


def _numeric_value(value: Any) -> float | None:
    if value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
