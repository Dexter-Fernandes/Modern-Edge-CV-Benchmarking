"""Build a TensorRT engine from any ONNX file with the TensorRT Python API.

Ultralytics cannot export the non-detection models (SAM, Depth Anything, Grounding DINO), so the
pod builds their engines here. `build_engine` is the generic part; `plan_config_engines` maps a
config's models to (onnx, engine, shapes) jobs so the engine names always match what the adapters
and `expected_artifact_path` look for.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .models import ModelError, artifact_paths

PRECISIONS = ("fp32", "fp16", "int8")
ENGINE_EXPORT = {"fp32": "tensorrt", "fp16": "tensorrt_fp16", "int8": "tensorrt_int8"}


class EngineBuildError(ModelError):
    """Raised when a TensorRT engine cannot be built."""


def parse_shape_spec(spec: str) -> tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """'point_coords=1x1x2,1x2x2,1x4x2' -> ('point_coords', min, opt, max)."""
    name, _, dims = spec.partition("=")
    parts = dims.split(",")
    try:
        shapes = tuple(tuple(int(d) for d in part.split("x")) for part in parts)
    except ValueError:
        shapes = ()
    if not name or len(shapes) != 3 or len({len(s) for s in shapes}) != 1:
        raise EngineBuildError(f"Bad --shape '{spec}': expected name=MINxDIMS,OPTxDIMS,MAXxDIMS, e.g. ids=1x1,1x4,1x8.")
    return name, shapes[0], shapes[1], shapes[2]


def build_engine(
    onnx_path: str | Path,
    output_path: str | Path,
    *,
    precision: str = "fp16",
    workspace_gb: float = 4.0,
    shapes: list[str] | None = None,
    calibration_dir: str | Path | None = None,
    trt: Any = None,
    log: Any = print,
) -> Path:
    """Parse `onnx_path`, build a serialized engine and write it to `output_path`.

    `shapes` are `--shape` specs for every dynamic input. INT8 needs `calibration_dir`: a directory of
    .npz files, each holding one array per network input name (already preprocessed).
    """
    onnx_path, output_path = Path(onnx_path), Path(output_path)
    if precision not in PRECISIONS:
        raise EngineBuildError(f"Unsupported precision '{precision}'. Use one of {PRECISIONS}.")
    if precision == "int8" and calibration_dir is None:
        raise EngineBuildError("INT8 needs calibration data: pass --calibration-dir (a directory of .npz files).")
    if not onnx_path.exists():
        raise EngineBuildError(f"ONNX file does not exist: {onnx_path}")
    if trt is None:
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise EngineBuildError('TensorRT is required: pip install -e ".[tensorrt]"') from exc

    profiles = {name: dims for name, *dims in (parse_shape_spec(s) for s in shapes or [])}
    messages: list[str] = []

    class _Logger(trt.ILogger):
        def __init__(self) -> None:
            super().__init__()

        def log(self, severity: Any, msg: str) -> None:
            messages.append(f"[{severity}] {msg}")
            log(f"[TensorRT {severity}] {msg}")

    logger = _Logger()
    builder = trt.Builder(logger)
    flag = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    network = builder.create_network(1 << int(flag) if flag is not None else 0)
    parser = trt.OnnxParser(network, logger)
    # parse_from_file resolves external-data ONNX files next to the model.
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise EngineBuildError(f"TensorRT could not parse {onnx_path}:\n" + "\n".join(errors or messages))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)

    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    dynamic = [t.name for t in inputs if any(d < 0 for d in t.shape)]
    unknown = sorted(set(profiles) - {t.name for t in inputs})
    if unknown:
        raise EngineBuildError(f"--shape names unknown input(s) {unknown}; the network has {[t.name for t in inputs]}.")
    missing = [name for name in dynamic if name not in profiles]
    if missing:
        raise EngineBuildError(
            f"Dynamic input(s) {missing} need an optimisation profile: pass --shape NAME=MIN,OPT,MAX for each."
        )
    if profiles:
        profile = builder.create_optimization_profile()
        for name, (low, opt, high) in profiles.items():
            profile.set_shape(name, low, opt, high)
        config.add_optimization_profile(profile)
        if precision == "int8":
            config.set_calibration_profile(profile)

    if precision == "int8":
        config.int8_calibrator = _make_calibrator(trt, Path(calibration_dir), [t.name for t in inputs], output_path)

    log(f"Building {precision} engine for {onnx_path.name} (workspace {workspace_gb} GB)...")
    start = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise EngineBuildError(
            f"TensorRT failed to build an engine for {onnx_path}. Builder messages:\n" + "\n".join(messages)
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(plan))
    log(f"Wrote {output_path} ({output_path.stat().st_size / 2**20:.1f} MiB) in {time.perf_counter() - start:.0f} s.")
    return output_path


def _make_calibrator(trt: Any, directory: Path, input_names: list[str], output_path: Path) -> Any:
    import numpy as np

    from .runtimes import _cuda_call, _import_cuda_driver

    files = sorted(directory.glob("*.npz"))
    if not files:
        raise EngineBuildError(f"No .npz calibration files in {directory}.")
    cuda = _import_cuda_driver()

    class _Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self) -> None:
            super().__init__()
            self.index = 0
            self.buffers: dict[str, Any] = {}
            self.cache = output_path.with_suffix(".calib")

        def get_batch_size(self) -> int:
            return 1

        def get_batch(self, names: list[str]) -> list[int] | None:
            if self.index >= len(files):
                return None
            sample = np.load(files[self.index])
            self.index += 1
            pointers = []
            for name in names:
                array = np.ascontiguousarray(sample[name])
                if name not in self.buffers:
                    self.buffers[name] = _cuda_call(cuda, "cuMemAlloc", int(array.nbytes))
                _cuda_call(cuda, "cuMemcpyHtoD", self.buffers[name], array.ctypes.data, int(array.nbytes))
                pointers.append(int(self.buffers[name]))
            return pointers

        def read_calibration_cache(self) -> bytes | None:
            return self.cache.read_bytes() if self.cache.exists() else None

        def write_calibration_cache(self, cache: bytes) -> None:
            self.cache.write_bytes(cache)

    return _Calibrator()


def plan_config_engines(
    config: dict[str, Any], models_dir: str | Path, model_ids: list[str], precision: str = "fp16"
) -> list[dict[str, Any]]:
    """Jobs {model, stage, onnx, output, shapes} for the configured models.

    Engine paths come from `artifact_paths`, so they match the names the adapters read. Per-stage
    optimisation profiles are the optional config key `tensorrt_shapes: {input: "MIN,OPT,MAX"}`
    (model-level for single-graph models, inside the stage mapping for `stages` models).
    """
    export = ENGINE_EXPORT[precision]
    by_id = {m["id"]: m for m in config["models"]}
    jobs = []
    for model_id in model_ids:
        model = by_id.get(model_id)
        if model is None:
            raise EngineBuildError(f"Unknown model id: {model_id}")
        if export not in model["exports"]:
            raise EngineBuildError(f"Model {model_id} does not declare the '{export}' export.")
        onnx_files = artifact_paths(models_dir, model, "onnx")
        engine_files = artifact_paths(models_dir, model, export)
        for stage, onnx in onnx_files.items():
            spec = model["stages"][stage] if model.get("stages") else model
            shapes = [f"{name}={dims}" for name, dims in spec.get("tensorrt_shapes", {}).items()]
            jobs.append(
                {"model": model_id, "stage": stage, "onnx": onnx, "output": engine_files[stage], "shapes": shapes}
            )
    return jobs
