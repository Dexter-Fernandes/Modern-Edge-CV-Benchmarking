import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helpers = load("pod_helpers", "scripts/pod_helpers.py")
ov_ir = load("openvino_ir", "scripts/export/openvino_ir.py")


class ProjectTests(unittest.TestCase):
    probe = {"config": "detection_v1", "model": "m", "device": "cpu", "seconds": 100.0, "images": 100, "rows": 2}

    def test_fast_row_runs_full(self):
        fast = {**self.probe, "seconds": 10.0}
        self.assertEqual(helpers.project(fast, 5000)["label"], "full")

    def test_row_over_twenty_minutes_falls_back_to_500_ids(self):
        plan = helpers.project(self.probe, 5000)
        self.assertEqual(plan["per_row_full_s"], 2500.0)
        self.assertEqual((plan["images"], plan["label"]), (500, "first-500-ids"))
        self.assertEqual(plan["total_s"], 500.0)

    def test_dataset_not_larger_than_fallback_never_falls_back(self):
        slow = {**self.probe, "seconds": 1000.0, "rows": 1}
        self.assertEqual(helpers.project(slow, 500)["label"], "full")

    def test_plan_writes_fallback_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.json").write_text(json.dumps(self.probe))
            out = Path(tmp) / "plan.tsv"
            helpers.main(["plan", tmp, "--plan-out", str(out)])
            self.assertEqual(out.read_text().strip(), "detection_v1\tm\tcpu\t500\tfirst-500-ids")


class TimingRowsTests(unittest.TestCase):
    def test_counts_only_planned_gpu_sync_and_async_4_8(self):
        def row(device, mode, concurrency, status="planned"):
            return {"device": device, "mode": mode, "concurrency": concurrency, "status": status}

        rows = [
            row("cuda", "sync", 1), row("cuda", "async", 1), row("cuda", "async", 4), row("cuda", "async", 8),
            row("cuda", "async", 8, "skipped"), row("cpu", "sync", 1),
        ]
        self.assertEqual(helpers.timing_rows(rows), 3)


class OpenVinoIrTests(unittest.TestCase):
    def test_ir_next_to_onnx(self):
        onnx = Path("models/artifacts/g/grounding_dino_tiny_800.onnx")
        self.assertEqual(ov_ir.ir_path(onnx), Path("models/artifacts/g/openvino/grounding_dino_tiny_800.xml"))
        self.assertEqual(ov_ir.ir_path(onnx, Path("x")), Path("x/grounding_dino_tiny_800.xml"))

    def test_existing_ir_is_not_reconverted(self):
        with tempfile.TemporaryDirectory() as tmp:
            onnx = Path(tmp) / "m.onnx"
            target = ov_ir.ir_path(onnx)
            target.parent.mkdir()
            target.write_text("ir")
            self.assertEqual(ov_ir.convert(onnx), target)
            self.assertEqual(target.read_text(), "ir")


if __name__ == "__main__":
    unittest.main()
