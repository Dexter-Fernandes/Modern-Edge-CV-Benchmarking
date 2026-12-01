"""Small helpers for scripts/runpod_run.sh. Run: python scripts/pod_helpers.py <command> ...

  check-env                 verify ONNX Runtime CUDA, TensorRT and the CPU/GPU onnxruntime clash (exit 0 ok)
  rows RESULTS_JSON         print status counts and every failed/skipped row with its reason
  has-async CONFIG          exit 0 if the config has an async mode
  models CONFIG             print the config's model ids
  timing-rows RESULTS_JSON  count the GPU timing rows of a dry run (sync, async 4 and 8)
  probe-record ...          write one cost-check probe measurement
  plan PROBE_DIR            project the full accuracy run from the probes; write the 500-id fallback plan
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

FULL_IMAGES = {"detection_v1": 5000, "segmentation_v1": 5000, "open_vocab_v1": 5000, "depth_v1": 654}
FALLBACK_IMAGES = 500
ROW_LIMIT_S = 20 * 60


def project(probe: dict, full_images: int) -> dict:
    """Projected seconds for one model x device accuracy pass over `full_images` images.

    The probe wall time includes model load, so it overestimates a little. A row projected over the
    20-minute limit switches to the first 500 val2017 ids and is labelled so.
    """
    rows = max(int(probe["rows"]), 1)
    per_row_s = probe["seconds"] / probe["images"] * full_images / rows
    over = per_row_s > ROW_LIMIT_S and full_images > FALLBACK_IMAGES
    images = FALLBACK_IMAGES if over else full_images
    total_s = probe["seconds"] / probe["images"] * images
    return {
        **{k: probe[k] for k in ("config", "model", "device")},
        "rows": rows,
        "per_row_full_s": per_row_s,
        "images": images,
        "label": f"first-{FALLBACK_IMAGES}-ids" if over else "full",
        "total_s": total_s,
    }


def cmd_check_env(_: argparse.Namespace) -> int:
    from importlib import metadata

    problems = []
    dists = {d.metadata["Name"].lower() for d in metadata.distributions()}
    if "onnxruntime" in dists:
        problems.append("cpu-onnxruntime-installed")
    try:
        import onnxruntime as ort
        import onnx
        from onnx import TensorProto, helper

        print("onnxruntime", ort.__version__, "providers", ort.get_available_providers())
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        node = helper.make_node("Identity", ["x"], ["y"])
        graph = helper.make_graph(
            [node],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        session = ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        if session.get_providers()[0] != "CUDAExecutionProvider":
            problems.append("ort-cuda-provider-not-loaded")
        print("onnx", onnx.__version__, "session providers", session.get_providers())
    except Exception as exc:  # noqa: BLE001 - report every failure as a problem line
        problems.append(f"ort-failed: {exc}")
    try:
        import tensorrt

        print("tensorrt", tensorrt.__version__)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"tensorrt-import-failed: {exc}")
    for name in ("torch", "openvino", "ultralytics", "nncf"):
        try:
            module = __import__(name)
            extra = f" cuda={module.cuda.is_available()} cuda_build={module.version.cuda}" if name == "torch" else ""
            print(name, getattr(module, "__version__", "?") + extra)
        except Exception as exc:  # noqa: BLE001
            print(name, "NOT IMPORTABLE:", exc)
    for problem in problems:
        print("PROBLEM:", problem)
    return 1 if problems else 0


def cmd_rows(args: argparse.Namespace) -> int:
    rows = json.loads(Path(args.results).read_text())["results"]
    print("status counts:", dict(Counter(row["status"] for row in rows)))
    for row in rows:
        if row["status"] in {"failed", "skipped"}:
            key = f"{row['model']} {row['runtime']} {row['device']} {row['mode']} c{row['concurrency']}"
            print(f"  {row['status'].upper():7} {key}: {str(row.get('reason', ''))[:240]}")
    return 0


def cmd_has_async(args: argparse.Namespace) -> int:
    import yaml

    config = yaml.safe_load(Path(args.config).read_text())
    return 0 if any("async" in rt.get("modes", []) for rt in config["runtimes"]) else 1


def cmd_models(args: argparse.Namespace) -> int:
    import yaml

    print("\n".join(m["id"] for m in yaml.safe_load(Path(args.config).read_text())["models"]))
    return 0


def timing_rows(rows: list[dict]) -> int:
    """GPU timing runs the speed policy asks for: sync, plus async at concurrency 4 and 8."""
    return sum(
        row["status"] == "planned"
        and row["device"] == "cuda"
        and (row["mode"] == "sync" or (row["mode"] == "async" and int(row["concurrency"]) in (4, 8)))
        for row in rows
    )


def cmd_timing_rows(args: argparse.Namespace) -> int:
    print(timing_rows(json.loads(Path(args.results).read_text())["results"]))
    return 0


def cmd_probe_record(args: argparse.Namespace) -> int:
    rows = json.loads(Path(args.results).read_text())["results"]
    probe = {
        "config": args.config_id,
        "model": args.model,
        "device": args.device,
        "seconds": args.seconds,
        "images": args.images,
        "rows": sum(row["status"] == "completed" for row in rows),
    }
    Path(args.out).write_text(json.dumps(probe))
    print(probe)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    plans = [
        project(json.loads(path.read_text()), FULL_IMAGES[json.loads(path.read_text())["config"]])
        for path in sorted(Path(args.probe_dir).glob("*.json"))
    ]
    lines = []
    for plan in plans:
        print(
            f"{plan['config']:16} {plan['model']:26} {plan['device']:5} rows={plan['rows']:<2} "
            f"per-row(full)={plan['per_row_full_s'] / 60:6.1f} min  -> {plan['images']} images ({plan['label']}) "
            f"{plan['total_s'] / 60:6.1f} min"
        )
        lines.append("\t".join(map(str, (plan["config"], plan["model"], plan["device"], plan["images"], plan["label"]))))
    print(f"Projected accuracy-pass total: {sum(p['total_s'] for p in plans) / 3600:.2f} h (excludes GPU timing, builds, installs)")
    Path(args.plan_out).write_text("\n".join(lines) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-env").set_defaults(func=cmd_check_env)
    p = sub.add_parser("rows")
    p.add_argument("results")
    p.set_defaults(func=cmd_rows)
    p = sub.add_parser("has-async")
    p.add_argument("config")
    p.set_defaults(func=cmd_has_async)
    p = sub.add_parser("models")
    p.add_argument("config")
    p.set_defaults(func=cmd_models)
    p = sub.add_parser("timing-rows")
    p.add_argument("results")
    p.set_defaults(func=cmd_timing_rows)
    p = sub.add_parser("probe-record")
    p.add_argument("--config-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--images", type=int, required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_probe_record)
    p = sub.add_parser("plan")
    p.add_argument("probe_dir")
    p.add_argument("--plan-out", required=True)
    p.set_defaults(func=cmd_plan)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
