import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from edgecvbench import detection, power
from edgecvbench.benchmark import BenchmarkError, BenchmarkSelection, run_benchmark
from edgecvbench.config import load_config
from test_benchmark import FakeRuntimeAdapter, _model_by_id, _write_fake_artifacts, _write_fake_coco_sample

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class AggregateTest(unittest.TestCase):
    def test_median_and_population_stdev(self) -> None:
        out = power.aggregate_repeats(
            [{"latency_mean_ms": m, "throughput_fps": f, "iterations": 5} for m, f in [(10.0, 100.0), (30.0, 90.0), (20.0, 95.0)]]
        )
        self.assertEqual((out["latency_mean_ms"], out["throughput_fps"], out["iterations"]), (20.0, 95.0, 5))
        self.assertEqual(out["repeats"], 3)
        self.assertAlmostEqual(out["latency_mean_ms_stdev"], 8.1650, places=3)

    def test_single_repeat_unchanged(self) -> None:
        out = power.aggregate_repeats([{"latency_mean_ms": 1.5, "latency_p95_ms": 2.0}])
        self.assertEqual(out, {"latency_mean_ms": 1.5, "latency_p95_ms": 2.0, "repeats": 1, "latency_mean_ms_stdev": ""})


class RaplTest(unittest.TestCase):
    def test_wraparound_math(self) -> None:
        self.assertEqual(power.rapl_delta_uj(100, 350, 1000), 250)
        self.assertEqual(power.rapl_delta_uj(900, 50, 1000), 150)

    def test_meter_reads_fake_file_with_wrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write(d / "max_energy_range_uj", "10000000")
            _write(d / "energy_uj", "9000000")
            meter = power.RaplMeter(d)
            meter.start()
            _write(d / "energy_uj", "1000000")  # wrapped: 1 J + 1 J = 2 J
            reading = meter.stop()
            self.assertAlmostEqual(reading["energy_j"], 2.0)
            cols = power.power_columns({**reading, "wall_s": 4.0}, frames=10)
            self.assertEqual((cols["power_mean_w"], cols["energy_j_per_frame"]), (0.5, 0.2))

    def test_unreadable_leaves_fields_empty_with_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write(d / "energy_uj", "1")
            meter = power.RaplMeter(d)
            with patch.object(Path, "read_text", side_effect=PermissionError):
                meter.start()
                reading = meter.stop()
            cols = power.power_columns(reading, frames=10)
            self.assertEqual((cols["power_mean_w"], cols["energy_j_per_frame"]), ("", ""))
            self.assertEqual(cols["power_source"], "unavailable: RAPL energy_uj not readable (permission denied)")


class NvmlTest(unittest.TestCase):
    class Fake:
        def __init__(self, counter: bool) -> None:
            self.counter, self.energy = counter, 1000

        def nvmlInit(self): pass
        def nvmlDeviceGetHandleByIndex(self, i): return "h"
        def nvmlDeviceGetPowerUsage(self, h): return 50000  # 50 W

        def nvmlDeviceGetTotalEnergyConsumption(self, h):
            if not self.counter:
                raise RuntimeError("not supported")
            self.energy += 7000
            return self.energy

    def test_total_energy_counter(self) -> None:
        meter = power.NvmlMeter(self.Fake(True), interval_s=0.01)
        meter.start()
        reading = meter.stop()
        self.assertAlmostEqual(reading["energy_j"], 7.0)
        self.assertIn("counter", reading["source"])

    def test_sampled_integration(self) -> None:
        import time
        meter = power.NvmlMeter(self.Fake(False), interval_s=0.01)
        meter.start()
        time.sleep(0.1)
        reading = meter.stop()
        self.assertAlmostEqual(reading["energy_j"] / reading["wall_s"], 50.0, delta=2.0)
        self.assertIn("sampled", reading["source"])

    def test_missing_nvml_degrades(self) -> None:
        class Broken:
            def nvmlInit(self): raise OSError("no driver")

        meter = power.NvmlMeter(Broken())
        meter.start()
        cols = power.power_columns(meter.stop(), frames=5)
        self.assertEqual(cols["power_mean_w"], "")
        self.assertTrue(cols["power_source"].startswith("unavailable: NVML not usable"))


class ConditionsTest(unittest.TestCase):
    def test_governors_and_temperature(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            for i, gov in enumerate(["performance", "performance"]):
                _write(r / f"cpu/cpu{i}/cpufreq/scaling_governor", gov + "\n")
            self.assertEqual(power.read_governors(r / "cpu"), "performance")
            _write(r / "cpu/cpu2/cpufreq/scaling_governor", "powersave\n")
            self.assertEqual(power.read_governors(r / "cpu"), "mixed: performance=2,powersave=1")
            self.assertTrue(power.read_governors(r / "none").startswith("unavailable:"))
            _write(r / "t/thermal_zone0/type", "acpitz\n")
            _write(r / "t/thermal_zone0/temp", "81000\n")
            _write(r / "t/thermal_zone1/type", "x86_pkg_temp\n")
            _write(r / "t/thermal_zone1/temp", "64500\n")
            self.assertEqual(power.read_cpu_temp_c(r / "t"), 64.5)

    def test_temperature_psutil_fallback_and_unavailable(self) -> None:
        entry = SimpleNamespace(label="Package id 0", current=55.0)
        fake = SimpleNamespace(sensors_temperatures=lambda: {"coretemp": [entry]})
        self.assertEqual(power.read_cpu_temp_c(Path("/nonexistent"), fake), 55.0)
        empty = SimpleNamespace(sensors_temperatures=lambda: {})
        self.assertTrue(power.read_cpu_temp_c(Path("/nonexistent"), empty).startswith("unavailable"))


@unittest.skipIf(detection.cv2 is None or detection.np is None, "vision dependencies unavailable")
class RepeatsBenchmarkTest(unittest.TestCase):
    def run_row(self, repeats: int) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = load_config(ROOT / "configs" / "detection_v1.yaml")
            _write_fake_coco_sample(root / "data")
            _write_fake_artifacts(root / "models", _model_by_id(config, "yolov8n"))
            return run_benchmark(
                config, data_dir=root / "data", models_dir=root / "models", output_dir=root / "out",
                selection=BenchmarkSelection("yolov8n", "onnxruntime", "cpu", "sync"), max_images=1,
                warmup_iterations=0, measurement_iterations=2, session_factory=FakeRuntimeAdapter,
                repeats=repeats,
            )["results"][0]

    def test_repeats(self) -> None:
        row = self.run_row(3)
        self.assertEqual(row["repeats"], 3)
        self.assertNotEqual(row["latency_mean_ms_stdev"], "")
        self.assertEqual(row["iterations"], 2)
        row = self.run_row(1)
        self.assertEqual((row["repeats"], row["latency_mean_ms_stdev"]), (1, ""))
        self.assertIn("governor_start", row)

    def test_invalid_repeats(self) -> None:
        with self.assertRaises(BenchmarkError):
            self.run_row(0)


if __name__ == "__main__":
    unittest.main()
