import tempfile
import unittest
from pathlib import Path

from edgecvbench.benchmark import BenchmarkSelection
from edgecvbench.paths import next_run_dir, next_suite_dir, next_suite_run_dir


class PathsTest(unittest.TestCase):
    def test_next_run_dir_uses_matching_zero_padded_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp)
            (outputs_root / "yolov8n-onnxruntime-cpu-run-001").mkdir()
            (outputs_root / "yolov8n-onnxruntime-cpu-run-023").mkdir()
            (outputs_root / "yolov8n-onnxruntime-cpu-run-abc").mkdir()
            (outputs_root / "yolov8n-openvino-cpu-run-099").mkdir()
            selection = BenchmarkSelection("yolov8n", "onnxruntime", "cpu", "sync")

            self.assertEqual(
                next_run_dir(outputs_root, selection),
                outputs_root / "yolov8n-onnxruntime-cpu-run-024",
            )

    def test_next_suite_dir_uses_matching_zero_padded_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp)
            (outputs_root / "suite-run-001").mkdir()
            (outputs_root / "suite-run-009").mkdir()
            (outputs_root / "suite-run-abc").mkdir()
            (outputs_root / "yolov8n-onnxruntime-cpu-run-099").mkdir()

            self.assertEqual(next_suite_dir(outputs_root), outputs_root / "suite-run-010")

    def test_next_suite_run_dir_skips_reserved_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs_root = Path(tmp)
            (outputs_root / "yolov8n-onnxruntime-cpu-run-001").mkdir()
            selection = BenchmarkSelection("yolov8n", "onnxruntime", "cpu", "sync")
            reserved = {outputs_root / "yolov8n-onnxruntime-cpu-run-002"}

            self.assertEqual(
                next_suite_run_dir(outputs_root, selection, reserved),
                outputs_root / "yolov8n-onnxruntime-cpu-run-003",
            )


if __name__ == "__main__":
    unittest.main()
