from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any


def collect_system_metadata() -> dict[str, Any]:
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "docker": _docker_version(),
        "nvidia": _nvidia_metadata(),
    }


def _docker_version() -> dict[str, Any]:
    if shutil.which("docker") is None:
        return {"available": False}

    result = _run(["docker", "--version"])
    return {"available": result["returncode"] == 0, **result}


def _nvidia_metadata() -> dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False}

    result = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    metadata: dict[str, Any] = {"available": result["returncode"] == 0, **result}
    if result["returncode"] == 0:
        metadata["gpus"] = _parse_nvidia_smi(result["stdout"])
    return metadata


def _parse_nvidia_smi(stdout: str) -> list[dict[str, str]]:
    gpus = []
    for line in stdout.splitlines():
        name, driver, memory = [part.strip() for part in line.split(",", maxsplit=2)]
        gpus.append({"name": name, "driver": driver, "memory_total": memory})
    return gpus


def _run(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": 1, "stdout": "", "stderr": str(exc)}

    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def write_metadata(path: str, metadata: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")

