from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from .config import ConfigError, expand_benchmark_matrix, load_config, summarize_config
from .metadata import collect_system_metadata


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
    prepare_data.set_defaults(func=cmd_prepare_data)

    prepare_models = subparsers.add_parser("prepare-models", help="Prepare model cache metadata.")
    prepare_models.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    prepare_models.add_argument("--models-dir", required=True, help="Mounted model cache directory.")
    prepare_models.set_defaults(func=cmd_prepare_models)

    benchmark = subparsers.add_parser("benchmark", help="Run or dry-run a benchmark matrix.")
    benchmark.add_argument("--config", required=True, help="Path to benchmark YAML config.")
    benchmark.add_argument("--data-dir", required=True, help="Mounted dataset cache directory.")
    benchmark.add_argument("--models-dir", required=True, help="Mounted model cache directory.")
    benchmark.add_argument("--output-dir", required=True, help="Benchmark output directory.")
    benchmark.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the planned matrix and system metadata without running inference.",
    )
    benchmark.set_defaults(func=cmd_benchmark)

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
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": args.dataset,
        "status": "scaffold_only",
        "message": "Dataset download/validation will be implemented in the data preparation milestone.",
        "expected_layout": {
            "images": "coco/val2017",
            "annotations": "coco/annotations/instances_val2017.json",
        },
    }
    _write_json(data_dir / "dataset_manifest.json", manifest)
    print(f"Wrote dataset scaffold manifest: {data_dir / 'dataset_manifest.json'}")
    return 0


def cmd_prepare_models(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "scaffold_only",
        "message": "Model download/export will be implemented in the model preparation milestone.",
        "models": [
            {
                "id": model["id"],
                "display_name": model["display_name"],
                "weights": model["weights"],
                "exports": model["exports"],
            }
            for model in config["models"]
        ],
    }
    _write_json(models_dir / "model_manifest.json", manifest)
    print(f"Wrote model scaffold manifest: {models_dir / 'model_manifest.json'}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.dry_run:
        print(
            "Real inference is not implemented yet. Use --dry-run to validate the planned matrix.",
            file=sys.stderr,
        )
        return 2

    matrix = expand_benchmark_matrix(config)
    _write_json(output_dir / "benchmark_plan.json", {"matrix": matrix})
    _write_json(output_dir / "system.json", collect_system_metadata())
    print(f"Wrote dry-run benchmark plan: {output_dir / 'benchmark_plan.json'}")
    print(f"Wrote system metadata: {output_dir / 'system.json'}")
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
    _write_markdown(output_dir / "report.md", rows)
    print(f"Wrote report artifacts to: {output_dir}")
    return 0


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
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Edge CV Benchmark Report\n\n")
        handle.write("This report was generated from benchmark results JSON.\n\n")
        handle.write(f"Rows: {len(rows)}\n")

