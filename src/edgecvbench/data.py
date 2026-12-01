from __future__ import annotations

import json
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """Raised when dataset preparation cannot complete."""


COCO2017_VAL = {
    "id": "coco2017",
    "split": "val2017",
    "image_root": Path("coco/val2017"),
    "annotation_file": Path("coco/annotations/instances_val2017.json"),
    "archives": [
        {
            "name": "val2017.zip",
            "url": "http://images.cocodataset.org/zips/val2017.zip",
            "extract_to": Path("coco"),
        },
        {
            "name": "annotations_trainval2017.zip",
            "url": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            "extract_to": Path("coco"),
        },
    ],
}


def prepare_dataset(
    dataset: str,
    data_dir: str | Path,
    *,
    download: bool = False,
    force: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    if dataset == "nyuv2":
        return _prepare_nyuv2(Path(data_dir), download=download, force=force, strict=strict)
    if dataset != COCO2017_VAL["id"]:
        raise DatasetError(f"Unsupported dataset '{dataset}'. Supported datasets: coco2017, nyuv2")

    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    download_events = []
    if download:
        download_events = _download_coco2017(root, force=force)

    manifest = _validate_coco2017(root)
    manifest["download"] = {
        "enabled": download,
        "force": force,
        "events": download_events,
    }

    if strict and manifest["status"] != "ready":
        missing = ", ".join(manifest["missing"])
        raise DatasetError(f"Dataset is not ready. Missing or incomplete: {missing}")

    return manifest


def _prepare_nyuv2(root: Path, *, download: bool, force: bool, strict: bool) -> dict[str, Any]:
    from . import nyuv2

    root.mkdir(parents=True, exist_ok=True)
    events = []
    if download:
        try:
            events = nyuv2.download_nyuv2(root, force=force)
        except (OSError, urllib.error.URLError, ImportError, KeyError) as exc:
            raise DatasetError(f"Failed to prepare nyuv2: {exc}") from exc
    manifest = nyuv2.validate_nyuv2(root)
    manifest["download"] = {"enabled": download, "force": force, "events": events}
    if strict and manifest["status"] != "ready":
        raise DatasetError(
            f"Dataset is not ready. Missing or incomplete: {', '.join(manifest['missing'])}"
        )
    return manifest


def _download_coco2017(root: Path, *, force: bool) -> list[dict[str, Any]]:
    downloads_dir = root / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    events = []

    for archive in COCO2017_VAL["archives"]:
        archive_path = downloads_dir / archive["name"]
        event: dict[str, Any] = {
            "archive": archive["name"],
            "url": archive["url"],
            "path": str(archive_path),
        }

        if archive_path.exists() and not force:
            event["status"] = "cached"
        else:
            try:
                _download_file(archive["url"], archive_path)
            except (OSError, urllib.error.URLError) as exc:
                raise DatasetError(f"Failed to download {archive['url']}: {exc}") from exc
            event["status"] = "downloaded"

        extract_to = root / archive["extract_to"]
        try:
            _safe_extract_zip(archive_path, extract_to)
        except (OSError, zipfile.BadZipFile) as exc:
            raise DatasetError(f"Failed to extract {archive_path}: {exc}") from exc

        event["extract_to"] = str(extract_to)
        events.append(event)

    return events


def _download_file(url: str, target: Path) -> None:
    tmp_target = target.with_suffix(target.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=60) as response:
        with tmp_target.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    tmp_target.replace(target)


def _safe_extract_zip(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            destination = (target_dir / member.filename).resolve()
            if not _is_within_directory(destination, target_root):
                raise DatasetError(f"Refusing to extract unsafe zip path: {member.filename}")
        archive.extractall(target_dir)


def _is_within_directory(path: Path, root: Path) -> bool:
    return path == root or str(path).startswith(str(root) + os.sep)


def _validate_coco2017(root: Path) -> dict[str, Any]:
    image_root = root / COCO2017_VAL["image_root"]
    annotation_file = root / COCO2017_VAL["annotation_file"]

    image_count = _count_images(image_root)
    annotation_summary = _annotation_summary(annotation_file)

    missing = []
    warnings = []
    if not image_root.exists():
        missing.append(str(COCO2017_VAL["image_root"]))
    if image_root.exists() and image_count == 0:
        missing.append(f"{COCO2017_VAL['image_root']}/*.jpg")
    if not annotation_file.exists():
        missing.append(str(COCO2017_VAL["annotation_file"]))
    if annotation_file.exists() and not annotation_summary["valid_json"]:
        missing.append(f"{COCO2017_VAL['annotation_file']} valid JSON")

    annotation_image_count = annotation_summary.get("image_count", 0)
    if image_count and annotation_image_count and image_count < annotation_image_count:
        warnings.append(
            "Image count is lower than annotation image count; this may be a development subset."
        )

    status = "ready" if not missing else "missing"
    return {
        "dataset": COCO2017_VAL["id"],
        "split": COCO2017_VAL["split"],
        "status": status,
        "root": str(root),
        "layout": {
            "images": {
                "path": str(COCO2017_VAL["image_root"]),
                "exists": image_root.exists(),
                "image_count": image_count,
            },
            "annotations": {
                "path": str(COCO2017_VAL["annotation_file"]),
                "exists": annotation_file.exists(),
                **annotation_summary,
            },
        },
        "missing": missing,
        "warnings": warnings,
    }


def _count_images(image_root: Path) -> int:
    if not image_root.exists():
        return 0
    return sum(1 for path in image_root.iterdir() if path.suffix.lower() in {".jpg", ".jpeg"})


def _annotation_summary(annotation_file: Path) -> dict[str, Any]:
    if not annotation_file.exists():
        return {
            "valid_json": False,
            "image_count": 0,
            "annotation_count": 0,
            "category_count": 0,
        }

    try:
        with annotation_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError:
        return {
            "valid_json": False,
            "image_count": 0,
            "annotation_count": 0,
            "category_count": 0,
        }

    return {
        "valid_json": True,
        "image_count": len(payload.get("images", [])),
        "annotation_count": len(payload.get("annotations", [])),
        "category_count": len(payload.get("categories", [])),
    }

