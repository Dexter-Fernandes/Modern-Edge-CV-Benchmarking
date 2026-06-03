from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only in incomplete environments
    yaml = None


class ConfigError(ValueError):
    """Raised when a benchmark config is missing required v1 fields."""


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file does not exist: {config_path}")
    if yaml is None:
        raise ConfigError("PyYAML is required to read benchmark config files.")

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    validate_config(config, config_path)
    return config


def validate_config(config: Any, path: Path | None = None) -> None:
    location = f" in {path}" if path else ""
    if not isinstance(config, dict):
        raise ConfigError(f"Expected a mapping at the top level{location}.")

    required_sections = ["project", "dataset", "models", "runtimes", "execution", "outputs"]
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ConfigError(f"Missing required config sections{location}: {', '.join(missing)}")

    _validate_models(config["models"])
    _validate_runtimes(config["runtimes"])
    _validate_execution(config["execution"])


def _validate_models(models: Any) -> None:
    if not isinstance(models, list) or not models:
        raise ConfigError("Config section 'models' must be a non-empty list.")

    required = {"id", "display_name", "weights", "exports"}
    for model in models:
        if not isinstance(model, dict):
            raise ConfigError("Each model entry must be a mapping.")
        missing = required - set(model)
        if missing:
            raise ConfigError(f"Model entry is missing fields: {', '.join(sorted(missing))}")


def _validate_runtimes(runtimes: Any) -> None:
    if not isinstance(runtimes, list) or not runtimes:
        raise ConfigError("Config section 'runtimes' must be a non-empty list.")

    required = {"id", "devices", "artifact", "modes"}
    for runtime in runtimes:
        if not isinstance(runtime, dict):
            raise ConfigError("Each runtime entry must be a mapping.")
        missing = required - set(runtime)
        if missing:
            raise ConfigError(f"Runtime entry is missing fields: {', '.join(sorted(missing))}")


def _validate_execution(execution: Any) -> None:
    if not isinstance(execution, dict):
        raise ConfigError("Config section 'execution' must be a mapping.")

    if execution.get("batch_size") != 1:
        raise ConfigError("V1 benchmark config must use batch_size: 1.")

    concurrency = execution.get("async_concurrency")
    if not isinstance(concurrency, list) or not all(isinstance(item, int) for item in concurrency):
        raise ConfigError("execution.async_concurrency must be a list of integers.")


def expand_benchmark_matrix(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    async_concurrency = config["execution"]["async_concurrency"]

    for model in config["models"]:
        supported_exports = set(model["exports"])
        for runtime in config["runtimes"]:
            supported = runtime["artifact"] in supported_exports
            for device in runtime["devices"]:
                for mode in runtime["modes"]:
                    concurrencies = [1] if mode == "sync" else async_concurrency
                    for concurrency in concurrencies:
                        rows.append(
                            {
                                "model": model["id"],
                                "runtime": runtime["id"],
                                "device": device,
                                "mode": mode,
                                "concurrency": concurrency,
                                "artifact": runtime["artifact"],
                                "status": "planned" if supported else "skipped",
                                "reason": "" if supported else "model does not declare required export",
                            }
                        )

    return rows


def summarize_config(config: dict[str, Any]) -> dict[str, Any]:
    matrix = expand_benchmark_matrix(config)
    return {
        "project": config["project"],
        "dataset": config["dataset"],
        "model_count": len(config["models"]),
        "runtime_count": len(config["runtimes"]),
        "matrix_rows": len(matrix),
        "planned_rows": sum(row["status"] == "planned" for row in matrix),
        "skipped_rows": sum(row["status"] == "skipped" for row in matrix),
    }

