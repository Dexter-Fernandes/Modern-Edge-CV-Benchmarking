from __future__ import annotations

import json
import os
import sys
from contextlib import redirect_stderr
from datetime import datetime, timezone
from importlib import import_module
from io import StringIO
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Callable, TextIO

from .benchmark import BenchmarkError, BenchmarkSelection
from .config import expand_benchmark_matrix, summarize_config
from .models import artifact_paths
from .paths import next_suite_dir, next_suite_run_dir
from .reporting import RESULT_FIELDS, write_markdown_report, write_results_csv
from .runtimes import onnxruntime_cuda_unavailable_reason, tensorrt_cuda_unavailable_reason
from .support import suite_unsupported_reason
from .tasks import load_task


def run_benchmark_suite(
    config: dict[str, Any],
    args: Any,
    *,
    run_benchmark_func: Callable[..., dict[str, Any]],
    collect_system_metadata_func: Callable[[], dict[str, Any]],
) -> Path:
    load_task(config)
    suite_dir = Path(args.output_dir) if args.output_dir else next_suite_dir(Path(args.outputs_root))
    suite_dir.mkdir(parents=True, exist_ok=True)
    outputs_root = Path(args.outputs_root)
    outputs_root.mkdir(parents=True, exist_ok=True)

    rows = filter_matrix(expand_benchmark_matrix(config), args)
    skip_accuracy = bool(getattr(args, "skip_accuracy", False))
    skip_timing = bool(getattr(args, "skip_timing", False))
    if skip_accuracy and skip_timing:
        raise BenchmarkError("--skip-accuracy and --skip-timing cannot both be set.")
    if skip_timing:
        # Accuracy does not depend on mode or concurrency: one row per model x runtime x device.
        first_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        for r in rows:
            first_rows.setdefault((r["model"], r["runtime"], r["device"]), r)
        rows = list(first_rows.values())
    accuracy_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    results_rows = []
    run_outputs = []
    reserved_run_dirs: set[Path] = set()
    total_rows = len(rows)
    progress = ProgressReporter(
        getattr(args, "progress", "auto"),
        total_rows=total_rows,
        rows=rows,
    )

    try:
        for row_index, row in enumerate(rows, start=1):
            progress.emit("start", row_index, total_rows, row, "running")
            result_row = progress.call_suppressing_stderr(
                lambda: suite_preflight_row(config, args, row),
                row_index=row_index,
            )
            if result_row is not None:
                results_rows.append(result_row)
                progress.emit("finish", row_index, total_rows, row, result_row["status"], result_row)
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
                progress.emit("finish", row_index, total_rows, row, dry_row["status"], dry_row)
                continue

            progress.start_requests(row, _measurement_iterations(config, args))
            run_kwargs = {
                "data_dir": args.data_dir,
                "models_dir": args.models_dir,
                "output_dir": output_dir,
                "selection": selection,
                "max_images": args.max_images,
                "warmup_iterations": args.warmup_iterations,
                "measurement_iterations": args.measurement_iterations,
                "skip_accuracy": skip_accuracy,
                "skip_timing": skip_timing,
                "accuracy_cache": accuracy_cache,
                "repeats": int(getattr(args, "repeats", 1)),
            }
            request_callback = progress.request_callback()
            if request_callback is not None:
                run_kwargs["progress_callback"] = request_callback

            try:
                run_results = progress.call_with_heartbeat(
                    row_index,
                    total_rows,
                    row,
                    lambda: run_benchmark_func(config, **run_kwargs),
                )
            except BenchmarkError as exc:
                failed_row = with_empty_metrics(row)
                failed_row["status"] = "failed"
                failed_row["reason"] = str(exc)
                failed_row["run_output_dir"] = str(output_dir)
                results_rows.append(failed_row)
                progress.emit("finish", row_index, total_rows, row, failed_row["status"], failed_row)
                continue

            write_json(output_dir / "results.json", run_results)
            write_json(output_dir / "system.json", collect_system_metadata_func())
            run_row = run_results["results"][0]
            run_row["run_output_dir"] = str(output_dir)
            results_rows.append(run_row)
            run_outputs.append(str(output_dir))
            progress.emit("finish", row_index, total_rows, row, run_row["status"], run_row)
    finally:
        progress.close()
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
        total_rows: int,
        rows: list[dict[str, Any]] | None = None,
        stream: TextIO | None = None,
        heartbeat_seconds: int = 60,
        inner_update_every: int = 10,
    ) -> None:
        self.stream = stream or sys.stderr
        self.mode = self._resolve_mode(mode)
        self.heartbeat_seconds = heartbeat_seconds
        self.inner_update_every = inner_update_every
        self._tqdm = self._load_tqdm() if self.mode == "tqdm" else None
        self._rich = self._load_rich() if self.mode == "rich" else None
        self._outer_bar = (
            self._tqdm(total=total_rows, desc="suite rows", unit="rows", file=self.stream)
            if self._tqdm is not None
            else None
        )
        self._rich_rows = self._build_rich_rows(rows or [])
        self._rich_completed_rows: list[dict[str, Any]] = []
        self._rich_console = None
        self._rich_live = None
        self._rich_suite_progress = None
        self._rich_suite_task = None
        self._rich_request_progress = None
        self._rich_request_task = None
        self._rich_output_stream: TextIO | None = None
        self._rich_dirty = False
        self._suppressed_stderr_rows: set[int] = set()
        self._first_suppressed_stderr_line = ""
        self._suppressed_stderr_reported = False
        if self._rich is not None:
            self._init_rich(total_rows)
        self._inner_bar: Any | None = None
        self._inner_pending = 0
        self._inner_lock = Lock()

    def emit(
        self,
        event: str,
        row_index: int,
        total_rows: int,
        row: dict[str, Any],
        status: str,
        result_row: dict[str, Any] | None = None,
    ) -> None:
        if self.mode == "off":
            return
        if self.mode == "tqdm":
            if event == "start" and self._outer_bar is not None:
                self._outer_bar.set_description(self._row_description(row))
            elif event == "finish":
                self.finish_requests()
                if self._outer_bar is not None:
                    self._outer_bar.update(1)
            return
        if self.mode == "rich":
            self._emit_rich(event, row_index, row, status, result_row)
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
        if self.mode in {"off", "tqdm"}:
            return func()
        if self.mode == "rich":
            return self._call_capturing_stderr(func, row_index=row_index)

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

    def call_suppressing_stderr(self, func: Callable[[], Any], *, row_index: int | None = None) -> Any:
        if self.mode != "rich":
            return func()
        return self._call_capturing_stderr(func, row_index=row_index)

    def _resolve_mode(self, mode: str) -> str:
        if mode == "auto":
            return "plain" if self.stream.isatty() else "off"
        return mode

    def start_requests(self, row: dict[str, Any], total_requests: int) -> None:
        if self.mode == "rich":
            self._start_rich_requests(row, total_requests)
            return
        if self.mode != "tqdm" or self._tqdm is None:
            return
        self.finish_requests()
        with self._inner_lock:
            self._inner_pending = 0
            self._inner_bar = self._tqdm(
                total=total_requests,
                desc=self._row_description(row),
                unit="requests",
                file=self.stream,
                leave=False,
            )

    def request_callback(self) -> Callable[[int], None] | None:
        if self.mode not in {"tqdm", "rich"}:
            return None

        def update(completed: int) -> None:
            self.request_completed(completed)

        return update

    def request_completed(self, completed: int) -> None:
        if completed < 1:
            return
        with self._inner_lock:
            if self.mode == "rich":
                if self._rich_request_progress is None or self._rich_request_task is None:
                    return
                self._inner_pending += completed
                if self._inner_pending >= self.inner_update_every:
                    self._rich_request_progress.update(
                        self._rich_request_task,
                        advance=self._inner_pending,
                    )
                    self._inner_pending = 0
                    self._refresh_rich()
                return
            if self._inner_bar is None:
                return
            self._inner_pending += completed
            if self._inner_pending >= self.inner_update_every:
                self._inner_bar.update(self._inner_pending)
                self._inner_pending = 0

    def finish_requests(self) -> None:
        if self.mode == "rich":
            self._finish_rich_requests()
            return
        if self.mode != "tqdm":
            return
        with self._inner_lock:
            if self._inner_bar is None:
                return
            if self._inner_pending:
                self._inner_bar.update(self._inner_pending)
                self._inner_pending = 0
            remaining = self._inner_bar.total - self._inner_bar.n
            if remaining > 0:
                self._inner_bar.update(remaining)
            self._inner_bar.close()
            self._inner_bar = None

    def close(self) -> None:
        self.finish_requests()
        if self._outer_bar is not None:
            self._outer_bar.close()
            self._outer_bar = None
        if self._rich_live is not None:
            self._rich_live.stop()
            self._rich_live = None
        if self._rich_output_stream is not None:
            self._rich_output_stream.close()
            self._rich_output_stream = None
        self._print_suppressed_stderr_summary()

    def _load_tqdm(self) -> Any:
        try:
            return import_module("tqdm").tqdm
        except ImportError as exc:
            raise BenchmarkError(
                "tqdm progress requires: python -m pip install -e '.[progress]'"
            ) from exc

    def _call_capturing_stderr(self, func: Callable[[], Any], *, row_index: int | None) -> Any:
        if self.mode == "rich":
            try:
                return self._call_capturing_fd_stderr(func, row_index=row_index)
            except OSError:
                pass

        captured = StringIO()
        try:
            with redirect_stderr(captured):
                return func()
        finally:
            self._record_suppressed_stderr(captured.getvalue(), row_index=row_index)
            if self._rich_dirty:
                self._refresh_rich()
                self._rich_dirty = False

    def _call_capturing_fd_stderr(self, func: Callable[[], Any], *, row_index: int | None) -> Any:
        read_fd, write_fd = os.pipe()
        saved_fd = os.dup(2)
        chunks: list[bytes] = []

        def read_stderr() -> None:
            with os.fdopen(read_fd, "rb", closefd=True) as pipe:
                while chunk := pipe.read(8192):
                    chunks.append(chunk)

        reader = Thread(target=read_stderr, daemon=True)
        python_stderr = StringIO()
        try:
            reader.start()
            os.dup2(write_fd, 2)
            with redirect_stderr(python_stderr):
                return func()
        finally:
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            os.close(write_fd)
            reader.join()
            native_stderr = b"".join(chunks).decode(errors="replace")
            self._record_suppressed_stderr(native_stderr, row_index=row_index)
            self._record_suppressed_stderr(python_stderr.getvalue(), row_index=row_index)
            if self._rich_dirty:
                self._refresh_rich()
                self._rich_dirty = False

    def _record_suppressed_stderr(self, text: str, *, row_index: int | None) -> None:
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if not first_line:
            return
        self._rich_dirty = True
        if row_index is not None:
            self._suppressed_stderr_rows.add(row_index)
        if not self._first_suppressed_stderr_line:
            self._first_suppressed_stderr_line = first_line

    def _print_suppressed_stderr_summary(self) -> None:
        if (
            self.mode != "rich"
            or self._suppressed_stderr_reported
            or not self._first_suppressed_stderr_line
        ):
            return
        self._suppressed_stderr_reported = True
        row_count = max(1, len(self._suppressed_stderr_rows))
        print(
            (
                f"Suppressed backend stderr during Rich progress from {row_count} row(s). "
                f"First warning: {self._first_suppressed_stderr_line}"
            ),
            file=self.stream,
        )

    def _load_rich(self) -> dict[str, Any]:
        try:
            console_module = import_module("rich.console")
            live_module = import_module("rich.live")
            progress_module = import_module("rich.progress")
            table_module = import_module("rich.table")
        except ImportError as exc:
            raise BenchmarkError(
                "rich progress requires: python -m pip install -e '.[progress]'"
            ) from exc
        return {
            "BarColumn": progress_module.BarColumn,
            "Console": console_module.Console,
            "Group": console_module.Group,
            "Live": live_module.Live,
            "Progress": progress_module.Progress,
            "Table": table_module.Table,
            "TextColumn": progress_module.TextColumn,
            "TimeElapsedColumn": progress_module.TimeElapsedColumn,
            "TimeRemainingColumn": progress_module.TimeRemainingColumn,
        }

    def _row_description(self, row: dict[str, Any]) -> str:
        return (
            f"{row['model']}/{row['runtime']}/{row['device']}/{row['mode']} "
            f"c={row['concurrency']}"
        )

    def _build_rich_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "index": index,
                "model": row["model"],
                "runtime": row["runtime"],
                "device": row["device"],
                "mode": row["mode"],
                "concurrency": row["concurrency"],
                "status": "pending",
                "AP": "",
                "latency_mean_ms": "",
                "throughput_fps": "",
            }
            for index, row in enumerate(rows, start=1)
        ]

    def _init_rich(self, total_rows: int) -> None:
        assert self._rich is not None
        self._rich_console = self._rich["Console"](file=self._rich_output_file())
        suite_columns = (
            self._rich["TextColumn"]("{task.description}"),
            self._rich["BarColumn"](),
            self._rich["TextColumn"]("{task.completed:.0f}/{task.total:.0f} rows"),
            self._rich["TextColumn"]("| elapsed"),
            self._rich["TimeElapsedColumn"](),
            self._rich["TextColumn"]("| remaining"),
            self._rich["TimeRemainingColumn"](),
        )
        request_columns = (
            self._rich["TextColumn"]("{task.description}"),
            self._rich["BarColumn"](),
            self._rich["TextColumn"]("{task.completed:.0f}/{task.total:.0f} requests"),
            self._rich["TextColumn"]("| elapsed"),
            self._rich["TimeElapsedColumn"](),
            self._rich["TextColumn"]("| remaining"),
            self._rich["TimeRemainingColumn"](),
        )
        self._rich_suite_progress = self._rich["Progress"](*suite_columns, console=self._rich_console)
        self._rich_suite_task = self._rich_suite_progress.add_task("suite rows", total=total_rows)
        self._rich_request_progress = self._rich["Progress"](*request_columns, console=self._rich_console)
        self._rich_request_task = self._rich_request_progress.add_task(
            "current row requests",
            total=0,
            visible=False,
        )
        self._rich_live = self._rich["Live"](
            self._render_rich(),
            console=self._rich_console,
            refresh_per_second=4,
            transient=True,
        )
        self._rich_live.start()

    def _rich_output_file(self) -> TextIO:
        try:
            fd = self.stream.fileno()
        except (AttributeError, OSError):
            return self.stream

        try:
            duplicate_fd = os.dup(fd)
        except OSError:
            return self.stream

        self._rich_output_stream = os.fdopen(
            duplicate_fd,
            "w",
            buffering=1,
            encoding=getattr(self.stream, "encoding", None) or "utf-8",
            errors="replace",
        )
        return self._rich_output_stream

    def _emit_rich(
        self,
        event: str,
        row_index: int,
        row: dict[str, Any],
        status: str,
        result_row: dict[str, Any] | None,
    ) -> None:
        if event == "start":
            if self._rich_suite_progress is not None and self._rich_suite_task is not None:
                self._rich_suite_progress.update(
                    self._rich_suite_task,
                    description=self._row_description(row),
                )
        elif event == "finish":
            self.finish_requests()
            self._append_rich_row(
                row_index,
                status=status,
                result_row=result_row,
            )
            if self._rich_suite_progress is not None and self._rich_suite_task is not None:
                self._rich_suite_progress.update(self._rich_suite_task, advance=1)
        self._refresh_rich()

    def _start_rich_requests(self, row: dict[str, Any], total_requests: int) -> None:
        self._finish_rich_requests()
        with self._inner_lock:
            self._inner_pending = 0
            if self._rich_request_progress is not None and self._rich_request_task is not None:
                self._rich_request_progress.reset(
                    self._rich_request_task,
                    total=total_requests,
                    completed=0,
                    description=self._row_description(row),
                    visible=True,
                )
        self._refresh_rich()

    def _finish_rich_requests(self) -> None:
        with self._inner_lock:
            if self._rich_request_progress is None or self._rich_request_task is None:
                return
            if self._inner_pending:
                self._rich_request_progress.update(
                    self._rich_request_task,
                    advance=self._inner_pending,
                )
                self._inner_pending = 0
            task = self._rich_request_progress.tasks[self._rich_request_task]
            remaining = task.total - task.completed if task.total is not None else 0
            if remaining > 0:
                self._rich_request_progress.update(self._rich_request_task, advance=remaining)
            self._rich_request_progress.update(self._rich_request_task, visible=False)
        self._refresh_rich()

    def _append_rich_row(
        self,
        row_index: int,
        *,
        status: str,
        result_row: dict[str, Any] | None = None,
    ) -> None:
        if status not in {"completed", "skipped", "failed", "planned"}:
            return
        if not 1 <= row_index <= len(self._rich_rows):
            return
        rich_row = dict(self._rich_rows[row_index - 1])
        rich_row["status"] = status
        if result_row is not None:
            rich_row["AP"] = result_row.get("AP", "")
            rich_row["latency_mean_ms"] = result_row.get("latency_mean_ms", "")
            rich_row["throughput_fps"] = result_row.get("throughput_fps", "")
        self._rich_completed_rows.append(rich_row)
        self._rich_completed_rows = self._rich_completed_rows[-5:]

    def _render_rich(self) -> Any:
        assert self._rich is not None
        return self._rich["Group"](
            self._rich_table(),
            self._rich_suite_progress,
            self._rich_request_progress,
        )

    def _rich_table(self) -> Any:
        assert self._rich is not None
        table = self._rich["Table"](title="benchmark-suite rows")
        for column in (
            "row",
            "model",
            "runtime",
            "device",
            "mode",
            "concurrency",
            "status",
            "AP",
            "latency_mean_ms",
            "throughput_fps",
        ):
            table.add_column(column)
        for row in self._rich_completed_rows:
            table.add_row(
                str(row["index"]),
                str(row["model"]),
                str(row["runtime"]),
                str(row["device"]),
                str(row["mode"]),
                str(row["concurrency"]),
                str(row["status"]),
                str(row["AP"]),
                str(row["latency_mean_ms"]),
                str(row["throughput_fps"]),
            )
        return table

    def _refresh_rich(self) -> None:
        if self._rich_live is not None:
            self._rich_live.update(self._render_rich(), refresh=True)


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


def _measurement_iterations(config: dict[str, Any], args: Any) -> int:
    if args.measurement_iterations is not None:
        return int(args.measurement_iterations)
    return int(config["execution"]["measurement_iterations"])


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
        and row["runtime"] in {"tensorrt", "tensorrt_fp16", "tensorrt_int8"}
        and row["device"] == "cuda"
    ):
        unavailable_reason = tensorrt_cuda_unavailable_reason()
        if unavailable_reason is not None:
            return skipped_suite_row(row, unavailable_reason)

    if (
        args.dry_run
        and row["runtime"] in {"onnxruntime", "tensorrt", "tensorrt_fp16", "tensorrt_int8"}
        and row["device"] == "cuda"
    ):
        return None

    artifact_path = next(
        (p for p in artifact_paths(args.models_dir, model, row["artifact"]).values() if not p.exists()), None
    )
    if artifact_path is not None:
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
