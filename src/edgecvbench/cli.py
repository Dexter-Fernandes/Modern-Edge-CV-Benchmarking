from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .benchmark import BenchmarkError, BenchmarkSelection, run_benchmark
from .config import ConfigError, load_config, summarize_config
from .data import DatasetError, prepare_dataset
from .engine_builder import PRECISIONS, build_engine, plan_config_engines
from .metadata import collect_system_metadata
from .models import EXPORT_FORMATS, ModelError, prepare_models
from .paths import next_run_dir
from .reporting import write_markdown_report, write_results_csv
from .suite import build_dry_run_results, run_benchmark_suite

DEFAULT_MODEL = "yolov8n"
DEFAULT_RUNTIME = "onnxruntime"
DEFAULT_DEVICE = "cpu"
DEFAULT_MODE = "sync"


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

    engine = subparsers.add_parser("build-engine", help="Build a TensorRT engine from ONNX (TensorRT Python API).")
    engine.add_argument("--onnx", help="ONNX file to convert (with --output).")
    engine.add_argument("--output", help="Engine file to write (with --onnx).")
    engine.add_argument("--config", help="Config naming the models (with --model and --models-dir).")
    engine.add_argument("--models-dir", help="Model cache directory (config mode).")
    engine.add_argument("--model", action="append", help="Config model id to build engines for. Repeatable.")
    engine.add_argument("--precision", choices=PRECISIONS, default="fp16")
    engine.add_argument("--workspace-gb", type=float, default=4.0, help="Builder workspace memory pool limit.")
    engine.add_argument(
        "--shape",
        action="append",
        default=[],
        metavar="NAME=MIN,OPT,MAX",
        help="Optimisation profile for a dynamic input, shapes as AxBxC, e.g. point_coords=1x1x2,1x2x2,1x4x2.",
    )
    engine.add_argument("--calibration-dir", help="INT8 only: directory of .npz files, one array per input name.")
    engine.add_argument("--force", action="store_true", help="Rebuild engines that already exist.")
    engine.set_defaults(func=cmd_build_engine)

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
    benchmark.add_argument(
        "--skip-accuracy",
        action="store_true",
        help="Run only the timed pass; accuracy columns stay empty.",
    )
    benchmark.add_argument(
        "--skip-timing",
        action="store_true",
        help="Run only the untimed accuracy pass; timing columns stay empty.",
    )
    benchmark.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Re-run the timed pass N times (each with warmup); rows report medians plus latency_mean_ms_stdev.",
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
    suite.add_argument(
        "--progress",
        choices=["auto", "plain", "json", "off", "tqdm", "rich"],
        default="auto",
        help="Progress output for benchmark-suite rows.",
    )
    suite.add_argument(
        "--skip-accuracy",
        action="store_true",
        help="Run only the timed pass; accuracy columns stay empty.",
    )
    suite.add_argument(
        "--skip-timing",
        action="store_true",
        help="Run only the untimed accuracy pass; timing columns stay empty.",
    )
    suite.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Re-run the timed pass N times (each with warmup); rows report medians plus latency_mean_ms_stdev.",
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
    name = "dataset_manifest.json" if args.dataset == "coco2017" else f"{args.dataset}_manifest.json"
    manifest_path = data_dir / name
    _write_json(manifest_path, manifest)
    print(f"Dataset status: {manifest['status']}")
    if manifest["missing"]:
        print("Missing or incomplete:")
        for item in manifest["missing"]:
            print(f"- {item}")
    for warning in manifest["warnings"]:
        print(f"Warning: {warning}")
    print(f"Wrote dataset manifest: {manifest_path}")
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


def cmd_build_engine(args: argparse.Namespace) -> int:
    if bool(args.onnx) == bool(args.config):
        raise ModelError("Use either --onnx/--output or --config/--models-dir/--model.")
    if args.onnx:
        if not args.output:
            raise ModelError("--onnx needs --output.")
        jobs = [{"onnx": args.onnx, "output": Path(args.output), "shapes": args.shape}]
    else:
        if not (args.models_dir and args.model):
            raise ModelError("--config needs --models-dir and at least one --model.")
        jobs = plan_config_engines(load_config(args.config), args.models_dir, args.model, args.precision)
        for job in jobs:
            job["shapes"] = [*job["shapes"], *args.shape]
    for job in jobs:
        if job["output"].exists() and not args.force:
            print(f"Engine exists, skipping: {job['output']}")
            continue
        build_engine(
            job["onnx"],
            job["output"],
            precision=args.precision,
            workspace_gb=args.workspace_gb,
            shapes=job["shapes"],
            calibration_dir=args.calibration_dir,
        )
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
            skip_accuracy=args.skip_accuracy,
            skip_timing=args.skip_timing,
            repeats=args.repeats,
        )
        _write_json(output_dir / "results.json", results)
        _write_json(output_dir / "system.json", collect_system_metadata())
        print(f"Wrote benchmark results: {output_dir / 'results.json'}")
        print(f"Wrote system metadata: {output_dir / 'system.json'}")
        return 0

    results = build_dry_run_results(config, args, output_dir)
    _write_json(output_dir / "results.json", results)
    _write_json(output_dir / "system.json", collect_system_metadata())
    print(f"Wrote dry-run results: {output_dir / 'results.json'}")
    print(f"Wrote system metadata: {output_dir / 'system.json'}")
    return 0


def cmd_benchmark_suite(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    suite_dir = run_benchmark_suite(
        config,
        args,
        run_benchmark_func=run_benchmark,
        collect_system_metadata_func=collect_system_metadata,
    )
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
    write_results_csv(output_dir / "results.csv", rows)
    write_markdown_report(output_dir / "report.md", results, rows)
    print(f"Wrote report artifacts to: {output_dir}")
    return 0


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
    return next_run_dir(Path(args.outputs_root), selection)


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
