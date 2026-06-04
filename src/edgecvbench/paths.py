from __future__ import annotations

from pathlib import Path
from typing import Any


def next_run_dir(outputs_root: Path, selection: Any) -> Path:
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
    selection: Any,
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
