"""System conditions (governor, temperature) and energy metering for the timed pass.

Every source degrades to an empty value plus a recorded reason; nothing here raises.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from statistics import median, pstdev
from typing import Any

CPU_SYSFS = Path("/sys/devices/system/cpu")
THERMAL_SYSFS = Path("/sys/class/thermal")
RAPL_DIR = Path("/sys/class/powercap/intel-rapl:0")


# ---- repeats -------------------------------------------------------------------------------

def aggregate_repeats(per_repeat: list[dict[str, Any]]) -> dict[str, Any]:
    """Median of every numeric column across repeats; stdev is the POPULATION stdev of the
    per-repeat latency means ('' for one repeat). N=1 returns the single repeat unchanged."""
    out = dict(per_repeat[0])
    if len(per_repeat) > 1:
        for key in out:
            values = [r[key] for r in per_repeat if isinstance(r.get(key), (int, float))]
            if len(values) == len(per_repeat):
                out[key] = round(median(values), 4) if isinstance(out[key], float) else median(values)
    means = [r["latency_mean_ms"] for r in per_repeat]
    out["repeats"] = len(per_repeat)
    out["latency_mean_ms_stdev"] = round(pstdev(means), 4) if len(means) > 1 else ""
    return out


# ---- governor / temperature ----------------------------------------------------------------

def read_governors(cpu_root: Path = CPU_SYSFS) -> str:
    """'performance' if all online CPUs agree, 'mixed: powersave=2,performance=2', or 'unavailable: <why>'."""
    counts: dict[str, int] = {}
    for path in sorted(Path(cpu_root).glob("cpu[0-9]*/cpufreq/scaling_governor")):
        try:
            name = path.read_text().strip()
        except OSError:
            continue
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return f"unavailable: no readable cpufreq/scaling_governor under {cpu_root}"
    if len(counts) == 1:
        return next(iter(counts))
    return "mixed: " + ",".join(f"{k}={v}" for k, v in counts.items())


def read_cpu_temp_c(thermal_root: Path = THERMAL_SYSFS, psutil_module: Any = None) -> float | str:
    """CPU package temperature in C: thermal zone 'x86_pkg_temp', else psutil coretemp 'Package id 0'.
    Returns 'unavailable: <why>' when neither exists."""
    for zone in sorted(Path(thermal_root).glob("thermal_zone*")):
        try:
            if (zone / "type").read_text().strip() == "x86_pkg_temp":
                return int((zone / "temp").read_text()) / 1000.0
        except (OSError, ValueError):
            continue
    try:
        if psutil_module is None:
            import psutil as psutil_module  # type: ignore[no-redef]
        for entries in psutil_module.sensors_temperatures().values():
            for entry in entries:
                if entry.label.startswith("Package id"):
                    return float(entry.current)
    except Exception:  # missing psutil, unsupported platform, ...
        pass
    return "unavailable: no x86_pkg_temp thermal zone or psutil package sensor"


def read_conditions(cpu_root: Path = CPU_SYSFS, thermal_root: Path = THERMAL_SYSFS) -> dict[str, Any]:
    return {"cpu_governor": read_governors(cpu_root), "cpu_package_temp_c": read_cpu_temp_c(thermal_root)}


# ---- energy meters -------------------------------------------------------------------------

def rapl_delta_uj(before: int, after: int, max_range_uj: int) -> int:
    """Energy between two RAPL counter reads, handling one wraparound."""
    return after - before if after >= before else after + max_range_uj - before


class RaplMeter:
    """Package energy from intel-rapl:0/energy_uj (needs read permission; often root-only)."""

    def __init__(self, rapl_dir: Path = RAPL_DIR) -> None:
        self.dir = Path(rapl_dir)
        self.reason = ""
        self._before = 0
        self._t0 = 0.0
        try:
            self._max = int((self.dir / "max_energy_range_uj").read_text())
        except (OSError, ValueError):
            self._max = 0  # only matters for wraparound; fall back to unavailable on read below

    def _read(self) -> int | None:
        try:
            return int((self.dir / "energy_uj").read_text())
        except PermissionError:
            self.reason = "unavailable: RAPL energy_uj not readable (permission denied)"
        except (OSError, ValueError) as exc:
            self.reason = f"unavailable: RAPL energy_uj not readable ({type(exc).__name__})"
        return None

    def start(self) -> None:
        self._before = self._read()
        self._t0 = time.perf_counter()

    def stop(self) -> dict[str, Any]:
        wall_s = time.perf_counter() - self._t0
        after = self._read() if self._before is not None else None
        if self._before is None or after is None:
            return {"source": self.reason}
        if after < self._before and not self._max:
            return {"source": "unavailable: RAPL counter wrapped and max_energy_range_uj not readable"}
        return {"energy_j": rapl_delta_uj(self._before, after, self._max) / 1e6, "wall_s": wall_s,
                "source": "rapl:intel-rapl:0 (CPU package)"}


class NvmlMeter:
    """GPU board energy via NVML: total-energy counter when supported, else sampled power integrated
    in a background thread (trapezoid rule)."""

    def __init__(self, nvml: Any = None, index: int = 0, interval_s: float = 0.05) -> None:
        self.reason = ""
        self.nvml, self.interval_s, self._handle = nvml, interval_s, None
        try:
            if self.nvml is None:
                import pynvml as nvml_module  # nvidia-ml-py

                self.nvml = nvml_module
            self.nvml.nvmlInit()
            self._handle = self.nvml.nvmlDeviceGetHandleByIndex(index)
        except Exception as exc:
            self.reason = f"unavailable: NVML not usable ({type(exc).__name__}: {exc})"

    def start(self) -> None:
        self._samples: list[tuple[float, float]] = []
        self._e0 = None
        self._stop = threading.Event()
        self._thread = None
        if self._handle is None:
            return
        try:
            self._e0 = self.nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)  # mJ
        except Exception:
            self._e0 = None  # counter unsupported (pre-Volta): integrate samples instead
        self._t0 = time.perf_counter()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        try:
            self._samples.append((time.perf_counter(), self.nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0))
        except Exception as exc:
            self.reason = f"unavailable: NVML power read failed ({type(exc).__name__}: {exc})"

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def stop(self) -> dict[str, Any]:
        if self._handle is None:
            return {"source": self.reason}
        self._stop.set()
        self._thread.join()
        self._sample()
        wall_s = time.perf_counter() - self._t0
        if self._e0 is not None:
            try:
                e1 = self.nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
                return {"energy_j": (e1 - self._e0) / 1000.0, "wall_s": wall_s, "source": "nvml total energy counter"}
            except Exception:
                pass
        if len(self._samples) < 2:
            return {"source": self.reason or "unavailable: NVML returned fewer than 2 power samples"}
        energy = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(self._samples, self._samples[1:]))
        return {"energy_j": energy, "wall_s": wall_s, "source": "nvml sampled power (trapezoid)"}


class NullMeter:
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def start(self) -> None:
        pass

    def stop(self) -> dict[str, Any]:
        return {"source": self.reason}


def make_meter(device: str) -> Any:
    if device == "cpu":
        return RaplMeter()
    if device == "cuda":
        return NvmlMeter()
    return NullMeter(f"unavailable: no power source for device {device!r}")


def power_columns(reading: dict[str, Any], frames: int) -> dict[str, Any]:
    """Row fields for one measured window. energy_j_per_frame = window energy / frames completed in it
    (async: frames = measured requests, window = whole wall time, so ramp-up/drain energy is included)."""
    if "energy_j" not in reading or frames < 1 or reading["wall_s"] <= 0:
        return {"power_mean_w": "", "energy_j_per_frame": "", "power_source": reading.get("source", "unavailable")}
    return {
        "power_mean_w": round(reading["energy_j"] / reading["wall_s"], 4),
        "energy_j_per_frame": round(reading["energy_j"] / frames, 6),
        "power_source": reading["source"],
    }
