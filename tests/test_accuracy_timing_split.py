import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from edgecvbench import detection
from edgecvbench.benchmark import (
    BenchmarkError,
    BenchmarkSelection,
    DetectionRequestResult,
    _stage_columns,
    run_benchmark,
)
from edgecvbench.config import load_config
from edgecvbench.suite import run_benchmark_suite
from edgecvbench.tasks import get_task
from test_benchmark import FakeRuntimeAdapter, _model_by_id, _write_fake_artifacts, _write_fake_coco_sample

ROOT = Path(__file__).resolve().parents[1]
SELECTION = BenchmarkSelection("yolov8n", "onnxruntime", "cpu", "sync")


class LowConfidenceAdapter(FakeRuntimeAdapter):
    def infer(self, input_tensor):
        output = super().infer(input_tensor)[0]
        output[0, 4, 0] = 0.1
        return [output]


@unittest.skipIf(detection.cv2 is None or detection.np is None, "vision dependencies unavailable")
class AccuracyTimingSplitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.data_dir, self.models_dir, self.out = root / "data", root / "models", root / "out"
        self.config = load_config(ROOT / "configs" / "detection_v1.yaml")
        _write_fake_coco_sample(self.data_dir)
        _write_fake_artifacts(self.models_dir, _model_by_id(self.config, "yolov8n"))

    def run_row(self, **kwargs):
        return run_benchmark(
            self.config,
            data_dir=self.data_dir,
            models_dir=self.models_dir,
            output_dir=self.out,
            selection=SELECTION,
            max_images=1,
            warmup_iterations=0,
            measurement_iterations=2,
            session_factory=LowConfidenceAdapter,
            **kwargs,
        )["results"][0]

    def test_low_confidence_detections_reach_evaluation_but_not_timed_postprocess(self) -> None:
        thresholds = []
        real = detection.postprocess_yolo_output

        def recording(outputs, info, **kwargs):
            result = real(outputs, info, **kwargs)
            thresholds.append((kwargs["confidence_threshold"], len(result)))
            return result

        with patch.object(detection, "postprocess_yolo_output", recording):
            row = self.run_row()

        self.assertEqual(thresholds[0], (0.001, 1))  # accuracy pass keeps the 0.1 detection
        self.assertEqual(thresholds[1:], [(0.25, 0), (0.25, 0)])  # timed pass drops it
        self.assertEqual(row["detections"], 1)
        self.assertEqual(row["evaluation_confidence_threshold"], 0.001)
        self.assertEqual(row["deployment_confidence_threshold"], 0.25)
        self.assertEqual((row["accuracy_pass"], row["timing_pass"]), ("run", "run"))

    def test_suite_runs_accuracy_once_per_model_runtime_device(self) -> None:
        args = argparse.Namespace(
            config="c", data_dir=self.data_dir, models_dir=self.models_dir, output_dir=str(self.out),
            outputs_root=str(self.out / "runs"), model="yolov8n", runtime="onnxruntime", device="cpu",
            mode=None, concurrency=None, max_images=1, warmup_iterations=0, measurement_iterations=2,
            dry_run=False, progress="off", skip_accuracy=False, skip_timing=False,
        )
        from edgecvbench.tasks import detection as detection_task

        with patch("edgecvbench.benchmark.OnnxRuntimeCpuAdapter", LowConfidenceAdapter), patch.object(
            detection_task, "evaluate_coco_predictions", wraps=detection_task.evaluate_coco_predictions
        ) as evaluator:
            suite_dir = run_benchmark_suite(
                self.config, args, run_benchmark_func=run_benchmark, collect_system_metadata_func=dict
            )

        import json

        rows = json.loads((suite_dir / "results.json").read_text())["results"]
        self.assertEqual(len(rows), 5)  # sync + async at 1, 2, 4, 8
        self.assertEqual(evaluator.call_count, 1)
        self.assertEqual([r["accuracy_pass"] for r in rows], ["run"] + ["reused"] * 4)
        self.assertEqual(len({r["AP"] for r in rows}), 1)

        args.skip_timing = True
        with patch("edgecvbench.benchmark.OnnxRuntimeCpuAdapter", LowConfidenceAdapter):
            suite_dir = run_benchmark_suite(
                self.config, args, run_benchmark_func=run_benchmark, collect_system_metadata_func=dict
            )
        rows = json.loads((suite_dir / "results.json").read_text())["results"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["accuracy_pass"], rows[0]["timing_pass"]), ("run", "skipped"))

    def test_skip_flags(self) -> None:
        with patch.object(detection, "postprocess_yolo_output", wraps=detection.postprocess_yolo_output) as spy:
            row = self.run_row(skip_accuracy=True)
            self.assertEqual({c.kwargs["confidence_threshold"] for c in spy.call_args_list}, {0.25})
        self.assertEqual((row["accuracy_pass"], row["timing_pass"]), ("skipped", "run"))
        self.assertEqual((row["AP"], row["predictions_file"]), ("", ""))
        self.assertGreater(row["latency_mean_ms"], 0)

        row = self.run_row(skip_timing=True)
        self.assertEqual((row["accuracy_pass"], row["timing_pass"]), ("run", "skipped"))
        self.assertEqual((row["latency_mean_ms"], row["iterations"]), ("", ""))
        self.assertEqual(row["AP"], 1.0)

        with self.assertRaises(BenchmarkError):
            self.run_row(skip_accuracy=True, skip_timing=True)


class TaskRegistryTest(unittest.TestCase):
    def test_detection_registered_and_unknown_task_rejected(self) -> None:
        task = get_task("detection")
        self.assertEqual(task.metric_columns[0], "AP")
        with self.assertRaises(ValueError):
            get_task("nope")

    def test_stage_columns_average_per_stage(self) -> None:
        def result(enc, dec):
            return DetectionRequestResult(1, [], 0, 0, 0, 0, {"encoder_ms": enc, "decoder_ms": dec})

        self.assertEqual(
            _stage_columns([result(1.0, 4.0), result(3.0, 6.0)]),
            {"decoder_mean_ms": 5.0, "encoder_mean_ms": 2.0},
        )
        self.assertEqual(_stage_columns([]), {})


if __name__ == "__main__":
    unittest.main()
