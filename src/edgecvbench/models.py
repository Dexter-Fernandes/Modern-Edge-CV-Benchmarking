from __future__ import annotations

import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable


class ModelError(ValueError):
    """Raised when model cache preparation cannot complete."""


EXPORT_FORMATS = ("onnx", "openvino", "tensorrt", "tensorrt_fp16")
ULTRALYTICS_EXPORT_FORMATS = {
    "onnx": "onnx",
    "openvino": "openvino",
    "tensorrt": "engine",
    "tensorrt_fp16": "engine",
}


def prepare_models(
    config: dict[str, Any],
    models_dir: str | Path,
    *,
    model_ids: Iterable[str] | None = None,
    download: bool = False,
    export_formats: Iterable[str] | None = None,
    force: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "weights").mkdir(parents=True, exist_ok=True)
    (root / "artifacts").mkdir(parents=True, exist_ok=True)

    requested_exports = normalize_export_formats(export_formats)
    selected_models = select_models(config, model_ids)
    events = []

    for model in selected_models:
        if download:
            events.append(_download_model_weights(model, root, force=force))
        if requested_exports:
            events.extend(_export_model_artifacts(model, root, requested_exports, config, force=force))

    required_exports = requested_exports or None
    manifest = _validate_model_cache(selected_models, root, required_exports=required_exports)
    manifest["selected_models"] = [model["id"] for model in selected_models]
    manifest["download"] = {"enabled": download, "force": force}
    manifest["export"] = {"formats": requested_exports, "force": force}
    manifest["events"] = events

    if strict and manifest["status"] != "ready":
        raise ModelError("Model cache is not ready. Missing: " + ", ".join(manifest["missing"]))

    return manifest


def select_models(config: dict[str, Any], model_ids: Iterable[str] | None) -> list[dict[str, Any]]:
    models = config["models"]
    if not model_ids:
        return models

    requested = list(dict.fromkeys(model_ids))
    by_id = {model["id"]: model for model in models}
    missing = [model_id for model_id in requested if model_id not in by_id]
    if missing:
        raise ModelError(f"Unknown model id(s): {', '.join(missing)}")

    return [by_id[model_id] for model_id in requested]


def normalize_export_formats(formats: Iterable[str] | None) -> list[str]:
    if not formats:
        return []

    normalized = []
    for item in formats:
        if item == "all":
            normalized.extend(EXPORT_FORMATS)
            continue
        if item not in EXPORT_FORMATS:
            raise ModelError(f"Unsupported export format '{item}'. Supported formats: {EXPORT_FORMATS}")
        normalized.append(item)

    return list(dict.fromkeys(normalized))


def expected_weight_path(models_dir: str | Path, model: dict[str, Any]) -> Path:
    return Path(models_dir) / "weights" / model["weights"]


def expected_artifact_path(models_dir: str | Path, model: dict[str, Any], export_format: str) -> Path:
    model_dir = Path(models_dir) / "artifacts" / model.get("artifact_dir", model["id"])
    if model.get("stages"):
        # Multi-graph model (e.g. SAM encoder + decoder): the directory holding the stage files.
        return model_dir
    if export_format in model.get("artifact_files", {}):  # e.g. depth: onnx -> model.onnx
        return model_dir / model["artifact_files"][export_format]
    if export_format == "openvino":
        return model_dir / "openvino"
    if export_format == "onnx":
        return model_dir / f"{model['id']}.onnx"
    if export_format == "tensorrt":
        return model_dir / f"{model['id']}.engine"
    if export_format == "tensorrt_fp16":
        return model_dir / f"{model['id']}-fp16.engine"
    raise ModelError(f"Unsupported export format '{export_format}'.")


def artifact_paths(models_dir: str | Path, model: dict[str, Any], export_format: str) -> dict[str, Path]:
    """Files that make up one artifact: {"model": path}, or {stage: path} for a model with `stages`
    (config: stages: {encoder: {onnx: encoder.onnx, ...}, decoder: {...}})."""
    if not model.get("stages"):
        return {"model": expected_artifact_path(models_dir, model, export_format)}
    directory = expected_artifact_path(models_dir, model, export_format)
    try:
        return {stage: directory / files[export_format] for stage, files in model["stages"].items()}
    except KeyError as exc:
        raise ModelError(f"Model {model['id']} has no '{export_format}' file for every stage.") from exc


def artifact_size_mb(path: str | Path | list[Path]) -> float:
    """On-disk size of an artifact file or directory (OpenVINO), or the sum over a list of
    files (multi-graph model), in MiB."""
    paths = [Path(item) for item in path] if isinstance(path, (list, tuple)) else [Path(path)]
    files = [
        f for p in paths for f in ([p] if p.is_file() else [i for i in p.rglob("*") if i.is_file()])
    ]
    return round(sum(item.stat().st_size for item in files) / (1024 * 1024), 2)


def load_params_m(models_dir: str | Path, model_id: str) -> float | None:
    """Millions of parameters from models/params.json (written by scripts/count_params.py), else None."""
    try:
        return json.loads((Path(models_dir) / "params.json").read_text())[model_id]["params_m"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _validate_model_cache(
    models: list[dict[str, Any]],
    root: Path,
    *,
    required_exports: list[str] | None = None,
) -> dict[str, Any]:
    model_entries = []
    missing = []

    for model in models:
        weight_path = expected_weight_path(root, model)
        model_missing = []
        weight_exists = weight_path.exists()
        if not weight_exists:
            model_missing.append(str(weight_path.relative_to(root)))

        export_entries = {}
        for export_format in model["exports"]:
            artifact_path = expected_artifact_path(root, model, export_format)
            artifact_exists = artifact_path.exists()
            artifact_type = "directory" if export_format == "openvino" else "file"
            export_entries[export_format] = {
                "path": str(artifact_path.relative_to(root)),
                "exists": artifact_exists,
                "type": artifact_type,
            }
            if not artifact_exists and _is_required_export(export_format, model, required_exports):
                model_missing.append(str(artifact_path.relative_to(root)))

        missing.extend(f"{model['id']}:{item}" for item in model_missing)
        model_entries.append(
            {
                "id": model["id"],
                "display_name": model["display_name"],
                "source": model.get("source", "unknown"),
                "weights": {
                    "path": str(weight_path.relative_to(root)),
                    "exists": weight_exists,
                    "bytes": weight_path.stat().st_size if weight_exists else 0,
                },
                "exports": export_entries,
                "params_m": load_params_m(root, model["id"]),
                "status": "ready" if not model_missing else "missing",
                "missing": model_missing,
            }
        )

    return {
        "status": "ready" if not missing else "missing",
        "models_dir": str(root),
        "required_exports": required_exports or "all",
        "models": model_entries,
        "missing": missing,
    }


def _is_required_export(
    export_format: str,
    model: dict[str, Any],
    required_exports: list[str] | None,
) -> bool:
    if required_exports is None:
        return True
    return export_format in required_exports and export_format in model["exports"]


def _download_model_weights(model: dict[str, Any], root: Path, *, force: bool) -> dict[str, Any]:
    weight_path = expected_weight_path(root, model)
    event = {
        "model": model["id"],
        "action": "download_weights",
        "path": str(weight_path.relative_to(root)),
    }

    if weight_path.exists() and not force:
        event["status"] = "cached"
        return event

    loader = _load_ultralytics_class(model)
    with _working_directory(weight_path.parent):
        loaded = loader(model["weights"])

    if not weight_path.exists():
        candidate_raw = getattr(loaded, "ckpt_path", "")
        candidate = Path(candidate_raw) if candidate_raw else None
        if candidate is not None and candidate.is_file():
            shutil.copy2(candidate, weight_path)

    if not weight_path.exists():
        raise ModelError(f"Ultralytics did not create expected weights file: {weight_path}")

    event["status"] = "downloaded"
    return event


def _export_model_artifacts(
    model: dict[str, Any],
    root: Path,
    requested_exports: list[str],
    config: dict[str, Any],
    *,
    force: bool,
) -> list[dict[str, Any]]:
    events = []
    weight_path = expected_weight_path(root, model)
    if not weight_path.exists():
        raise ModelError(
            f"Cannot export {model['id']} because source weights are missing: "
            f"{weight_path.relative_to(root)}"
        )

    unsupported = [fmt for fmt in requested_exports if fmt not in model["exports"]]
    if unsupported:
        raise ModelError(f"Model {model['id']} does not support exports: {', '.join(unsupported)}")

    pending_exports = []
    for export_format in requested_exports:
        destination = expected_artifact_path(root, model, export_format)
        event = {
            "model": model["id"],
            "action": "export",
            "format": export_format,
            "path": str(destination.relative_to(root)),
        }

        if destination.exists() and not force:
            event["status"] = "cached"
            events.append(event)
            continue
        pending_exports.append((export_format, destination, event))

    if not pending_exports:
        return events

    loader = _load_ultralytics_class(model)
    image_size = config["execution"]["image_size"]
    batch_size = config["execution"]["batch_size"]
    loaded = loader(str(weight_path))

    for export_format, destination, event in pending_exports:
        destination.parent.mkdir(parents=True, exist_ok=True)
        export_kwargs = {"half": True} if export_format == "tensorrt_fp16" else {}
        exported = loaded.export(
            format=ULTRALYTICS_EXPORT_FORMATS[export_format],
            imgsz=image_size,
            batch=batch_size,
            **export_kwargs,
        )
        _materialize_export(Path(exported), destination, force=force)
        event["status"] = "exported"
        events.append(event)

    return events


def _load_ultralytics_class(model: dict[str, Any]) -> Any:
    if model.get("source") != "ultralytics":
        raise ModelError(f"Unsupported model source for {model['id']}: {model.get('source')}")

    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:
        raise ModelError(
            "Ultralytics is required for model download/export. "
            'Install the vision extras with: pip install -e ".[vision]"'
        ) from exc

    if model["weights"].startswith("rtdetr"):
        return RTDETR
    return YOLO


def _materialize_export(exported_path: Path, destination: Path, *, force: bool) -> None:
    if not exported_path.exists():
        raise ModelError(f"Export did not create an artifact: {exported_path}")

    if exported_path.resolve() == destination.resolve():
        return

    if destination.exists() and force:
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()

    if exported_path.is_dir():
        shutil.copytree(exported_path, destination, dirs_exist_ok=force)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported_path, destination)


@contextmanager
def _working_directory(path: Path) -> Any:
    previous = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)
