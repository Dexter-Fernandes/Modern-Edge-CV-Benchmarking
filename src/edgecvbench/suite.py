from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from typing import Any, Callable, TextIO

from .benchmark import BenchmarkError, BenchmarkSelection
from .config import expand_benchmark_matrix, summarize_config
from .models import expected_artifact_path
from .paths import next_suite_dir, next_suite_run_dir
from .reporting import RESULT_FIELDS, write_markdown_report, write_results_csv
from .runtimes import onnxruntime_cuda_unavailable_reason, tensorrt_cuda_unavailable_reason
from .support import suite_unsupported_reason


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
    progress = ProgressReporter(getattr(args, "progress", "auto"))
    total_rows = len(rows)

    for row_index, row in enumerate(rows, start=1):
        progress.emit("start", row_index, total_rows, row, "running")
        result_row = suite_preflight_row(config, args, row)
        if result_row is not None:
            results_rows.append(result_row)
            progress.emit("finish", row_index, total_rows, row, result_row["status"])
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
            progress.emit("finish", row_index, total_rows, row, dry_row["status"])
            continue

        try:
            run_results = progress.call_with_heartbeat(
                row_index,
                total_rows,
                row,
                lambda: run_benchmark_func(
                    config,
                    data_dir=args.data_dir,
                    models_dir=args.models_dir,
                    output_dir=output_dir,
                    selection=selection,
                    max_images=args.max_images,
                    warmup_iterations=args.warmup_iterations,
                    measurement_iterations=args.measurement_iterations,
                ),
            )
        except BenchmarkError as exc:
            failed_row = with_empty_metrics(row)
            failed_row["status"] = "failed"
            failed_row["reason"] = str(exc)
            failed_row["run_output_dir"] = str(output_dir)
            results_rows.append(failed_row)
            progress.emit("finish", row_index, total_rows, row, failed_row["status"])
            continue

        write_json(output_dir / "results.json", run_results)
        write_json(output_dir / "system.json", collect_system_metadata_func())
        run_row = run_results["results"][0]
        run_row["run_output_dir"] = str(output_dir)
        results_rows.append(run_row)
        run_outputs.append(str(output_dir))
        progress.emit("finish", row_index, total_rows, row, run_row["status"])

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


class ProgressReporter:
    def __init__(
        self,
        mode: str,
        *,
        stream: TextIO | None = None,
        heartbeat_seconds: int = 60,
    ) -> None:
        self.stream = stream or sys.stderr
        self.mode = self._resolve_mode(mode)
        self.heartbeat_seconds = heartbeat_seconds

    def emit(
        self,
        event: str,
        row_index: int,
        total_rows: int,
        row: dict[str, Any],
        status: str,
    ) -> None:
        if self.mode == "off":
            return

        payload = {
            "event": event,
            "row_index": row_index,
            "total_rows": total_rows,
            "model": row["model"],
            "runtime": row["runtime"],
            "device": row["device"],
            "mode": row["mode"],
            "concurrency": row["concurrency"],
            "status": status,
        }
        if self.mode == "json":
            print(json.dumps(payload, sort_keys=True), file=self.stream, flush=True)
            return

        print(
            (
                f"[{row_index}/{total_rows}] {event} "
                f"{row['model']}/{row['runtime']}/{row['device']}/{row['mode']} "
                f"concurrency={row['concurrency']} status={status}"
            ),
            file=self.stream,
            flush=True,
        )

    def call_with_heartbeat(
        self,
        row_index: int,
        total_rows: int,
        row: dict[str, Any],
        func: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        if self.mode == "off":
            return func()

        stop = Event()

        def emit_heartbeats() -> None:
            while not stop.wait(self.heartbeat_seconds):
                self.emit("heartbeat", row_index, total_rows, row, "running")

        thread = Thread(target=emit_heartbeats, daemon=True)
        thread.start()
        try:
            return func()
        finally:
            stop.set()
            thread.join()

    def _resolve_mode(self, mode: str) -> str:
        if mode == "auto":
            return "plain" if self.stream.isatty() else "off"
        return mode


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

    unsupported_reason = suite_unsupported_reason(row)
    if unsupported_reason is not None:
        return skipped_suite_row(row, unsupported_reason)

    if (
        not args.dry_run
        and row["runtime"] == "onnxruntime"
        and row["device"] == "cuda"
    ):
        unavailable_reason = onnxruntime_cuda_unavailable_reason()
        if unavailable_reason is not None:
            return skipped_suite_row(row, unavailable_reason)

    if (
        not args.dry_run
        and row["runtime"] == "tensorrt"
        and row["device"] == "cuda"
    ):
        unavailable_reason = tensorrt_cuda_unavailable_reason()
        if unavailable_reason is not None:
            return skipped_suite_row(row, unavailable_reason)

    if (
        args.dry_run
        and row["runtime"] in {"onnxruntime", "tensorrt"}
        and row["device"] == "cuda"
    ):
        return None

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
