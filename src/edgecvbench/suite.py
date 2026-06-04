from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .benchmark import BenchmarkError, BenchmarkSelection
from .config import expand_benchmark_matrix, summarize_config
from .models import expected_artifact_path
from .reporting import RESULT_FIELDS, write_markdown_report, write_results_csv


def run_benchmark_suite(
    config: dict[str, Any],
    args: Any,
    *,
    run_benchmark_func: Callable[..., dict[str, Any]],
    collect_system_metadata_func: Callable[[], dict[str, Any]],
) -> Path:
    suite_dir = Path(args.output_dir) if args.output_dir else next_suite_dir(Path(args.outputs_root))
    suite_dir.mkdir(parents=True, exist_ok=True)
    outputs_root = Path(args.outputs_root)
    outputs_root.mkdir(parents=True, exist_ok=True)

    rows = filter_matrix(expand_benchmark_matrix(config), args)
    results_rows = []
    run_outputs = []
    reserved_run_dirs: set[Path] = set()

    for row in rows:
        result_row = suite_preflight_row(config, args, row)
        if result_row is not None:
            results_rows.append(result_row)
            continue

        selection = selection_from_row(row)
        output_dir = next_suite_run_dir(outputs_root, selection, reserved_run_dirs)
        reserved_run_dirs.add(output_dir)

        if args.dry_run:
            dry_row = with_empty_metrics(row)
            dry_row["status"] = "planned"
            dry_row["reason"] = "dry run"
            dry_row["run_output_dir"] = str(output_dir)
            results_rows.append(dry_row)
            run_outputs.append(str(output_dir))
            continue

        try:
            run_results = run_benchmark_func(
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
            failed_row = with_empty_metrics(row)
            failed_row["status"] = "failed"
            failed_row["reason"] = str(exc)
            failed_row["run_output_dir"] = str(output_dir)
            results_rows.append(failed_row)
            continue

        write_json(output_dir / "results.json", run_results)
        write_json(output_dir / "system.json", collect_system_metadata_func())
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
        "summary": summarize_rows(config, results_rows),
        "results": results_rows,
    }
    write_json(suite_dir / "results.json", suite_results)
    write_json(suite_dir / "system.json", collect_system_metadata_func())
    write_results_csv(suite_dir / "results.csv", results_rows)
    write_markdown_report(suite_dir / "report.md", suite_results, results_rows)
    return suite_dir


def build_dry_run_results(
    config: dict[str, Any],
    args: Any,
    output_dir: Path,
) -> dict[str, Any]:
    rows = [with_empty_metrics(row) for row in filter_matrix(expand_benchmark_matrix(config), args)]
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
        "summary": summarize_rows(config, rows),
        "results": rows,
    }


def with_empty_metrics(row: dict[str, Any]) -> dict[str, Any]:
    result_row = {field: "" for field in RESULT_FIELDS}
    result_row.update(row)
    return result_row


def suite_preflight_row(
    config: dict[str, Any],
    args: Any,
    row: dict[str, Any],
) -> dict[str, Any] | None:
    if row["status"] == "skipped":
        return skipped_suite_row(row, row["reason"])

    model = model_config(config, row["model"])
    if model is None:
        return skipped_suite_row(row, "model is not present in config")

    if row["device"] == "cuda":
        return skipped_suite_row(
            row,
            "CUDA/NVIDIA GPU benchmark path is not implemented or hardware is unavailable",
        )

    if row["model"] != "yolov8n":
        return skipped_suite_row(row, "benchmark path is not implemented for this model")

    if row["runtime"] not in {"onnxruntime", "openvino"}:
        return skipped_suite_row(row, "benchmark path is not implemented for this runtime")

    if row["device"] != "cpu":
        return skipped_suite_row(row, "benchmark path is not implemented for this device")

    artifact_path = expected_artifact_path(args.models_dir, model, row["artifact"])
    if not artifact_path.exists():
        return skipped_suite_row(
            row,
            f"missing artifact: {artifact_path}; run prepare-models --model {row['model']} --export {row['artifact']}",
        )

    return None


def skipped_suite_row(row: dict[str, Any], reason: str) -> dict[str, Any]:
    result_row = with_empty_metrics(row)
    result_row["status"] = "skipped"
    result_row["reason"] = reason
    return result_row


def selection_from_row(row: dict[str, Any]) -> BenchmarkSelection:
    return BenchmarkSelection(
        model=row["model"],
        runtime=row["runtime"],
        device=row["device"],
        mode=row["mode"],
        concurrency=int(row["concurrency"]),
    )


def next_run_dir(outputs_root: Path, selection: BenchmarkSelection) -> Path:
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


def next_suite_run_dir(
    outputs_root: Path,
    selection: BenchmarkSelection,
    reserved_run_dirs: set[Path],
) -> Path:
    candidate = next_run_dir(outputs_root, selection)
    prefix = f"{selection.model}-{selection.runtime}-{selection.device}-run-"
    while candidate in reserved_run_dirs:
        suffix = candidate.name[len(prefix) :]
        candidate = outputs_root / f"{prefix}{int(suffix) + 1:03d}"
    return candidate


def next_suite_dir(outputs_root: Path) -> Path:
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


def filter_matrix(rows: list[dict[str, Any]], args: Any) -> list[dict[str, Any]]:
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


def summarize_rows(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def model_config(config: dict[str, Any], model_id: str) -> dict[str, Any] | None:
    for model in config["models"]:
        if model["id"] == model_id:
            return model
    return None


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
