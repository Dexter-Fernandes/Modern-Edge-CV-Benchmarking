import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from edgecvbench.cli import main
from edgecvbench.suite import ProgressReporter


ROOT = Path(__file__).resolve().parents[1]


class CliWorkflowTest(unittest.TestCase):
    def test_dry_run_workflow_writes_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            models_dir = tmp_path / "models"
            output_dir = tmp_path / "outputs" / "smoke"
            config = ROOT / "configs" / "detection_v1.yaml"

            self.assertEqual(
                main(["prepare-data", "--dataset", "coco2017", "--data-dir", str(data_dir)]),
                0,
            )
            self.assertEqual(
                main(["prepare-models", "--config", str(config), "--models-dir", str(models_dir)]),
                0,
            )

            with patch(
                "edgecvbench.cli.collect_system_metadata",
                return_value={"python": {"version": "test"}},
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(data_dir),
                            "--models-dir",
                            str(models_dir),
                            "--output-dir",
                            str(output_dir),
                            "--dry-run",
                        ]
                    ),
                    0,
                )

            self.assertTrue((data_dir / "dataset_manifest.json").exists())
            self.assertTrue((models_dir / "model_manifest.json").exists())
            self.assertTrue((output_dir / "results.json").exists())
            self.assertTrue((output_dir / "system.json").exists())
            self.assertFalse((output_dir / "benchmark_plan.json").exists())

            with (output_dir / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(results["schema_version"], 1)
            self.assertEqual(results["run"]["kind"], "dry_run")
            self.assertEqual(len(results["results"]), 60)
            self.assertEqual(results["results"][0]["status"], "planned")
            self.assertEqual(results["results"][0]["AP"], "")

            self.assertEqual(main(["report", "--results", str(output_dir / "results.json")]), 0)
            self.assertTrue((output_dir / "results.csv").exists())
            self.assertTrue((output_dir / "report.md").exists())

            with (output_dir / "results.csv").open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 60)
            self.assertEqual(rows[0]["status"], "planned")

    def test_benchmark_auto_allocates_next_padded_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            outputs_root.mkdir()
            (outputs_root / "yolov8n-onnxruntime-cpu-run-001").mkdir()
            (outputs_root / "yolov8n-onnxruntime-cpu-run-002").mkdir()
            (outputs_root / "yolov8n-onnxruntime-cpu-run-023").mkdir()
            (outputs_root / "yolov8n-onnxruntime-cpu-run-abc").mkdir()
            (outputs_root / "yolov8n-openvino-cpu-run-099").mkdir()

            config = ROOT / "configs" / "detection_v1.yaml"

            with patch(
                "edgecvbench.cli.collect_system_metadata",
                return_value={"python": {"version": "test"}},
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(tmp_path / "models"),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov8n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cpu",
                            "--mode",
                            "sync",
                            "--dry-run",
                        ]
                    ),
                    0,
                )

            run_dir = outputs_root / "yolov8n-onnxruntime-cpu-run-024"
            self.assertTrue((run_dir / "results.json").exists())
            self.assertTrue((run_dir / "system.json").exists())

            with (run_dir / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(results["run"]["output_dir"], str(run_dir))
            self.assertEqual(len(results["results"]), 1)

    def test_benchmark_dry_run_filters_async_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            output_dir = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"

            with patch(
                "edgecvbench.cli.collect_system_metadata",
                return_value={"python": {"version": "test"}},
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(tmp_path / "models"),
                            "--output-dir",
                            str(output_dir),
                            "--model",
                            "yolov8n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cpu",
                            "--mode",
                            "async",
                            "--concurrency",
                            "4",
                            "--dry-run",
                        ]
                    ),
                    0,
                )

            with (output_dir / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(len(results["results"]), 1)
            self.assertEqual(results["results"][0]["mode"], "async")
            self.assertEqual(results["results"][0]["concurrency"], 4)

    def test_benchmark_suite_runs_supported_rows_and_writes_combined_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            data_dir = tmp_path / "data"
            models_dir = tmp_path / "models"
            config = ROOT / "configs" / "detection_v1.yaml"
            artifact_path = models_dir / "artifacts" / "yolov8n" / "yolov8n.onnx"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            def fake_run_benchmark(config, **kwargs):
                output_dir = Path(kwargs["output_dir"])
                output_dir.mkdir(parents=True, exist_ok=True)
                selection = kwargs["selection"]
                return {
                    "schema_version": 1,
                    "run": {"kind": "benchmark"},
                    "summary": {"matrix_rows": 1, "planned_rows": 1, "skipped_rows": 0},
                    "results": [
                        {
                            "model": selection.model,
                            "runtime": selection.runtime,
                            "device": selection.device,
                            "mode": selection.mode,
                            "concurrency": selection.concurrency,
                            "artifact": "onnx",
                            "status": "completed",
                            "reason": "",
                            "AP": 0.1,
                            "AP50": 0.2,
                            "AP75": 0.3,
                            "APs": 0.4,
                            "APm": 0.5,
                            "APl": 0.6,
                            "latency_mean_ms": 1.0,
                            "latency_median_ms": 1.0,
                            "latency_p95_ms": 1.0,
                            "latency_p99_ms": 1.0,
                            "throughput_fps": 100.0,
                            "preprocess_mean_ms": 0.1,
                            "inference_mean_ms": 0.8,
                            "postprocess_mean_ms": 0.1,
                            "images_loaded": 1,
                            "evaluation_images": 1,
                            "iterations": 1,
                            "detections": 1,
                            "predictions_file": str(output_dir / "predictions.coco.json"),
                            "python_version": "3.test",
                            "runtime_version": "runtime.test",
                            "numpy_version": "numpy.test",
                            "opencv_version": "opencv.test",
                            "pycocotools_version": "coco.test",
                            "ultralytics_version": "ultra.test",
                        }
                    ],
                }

            with patch("edgecvbench.cli.run_benchmark", side_effect=fake_run_benchmark), patch(
                "edgecvbench.cli.collect_system_metadata",
                return_value={"python": {"version": "test"}},
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(data_dir),
                            "--models-dir",
                            str(models_dir),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov8n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cpu",
                            "--mode",
                            "sync",
                            "--max-images",
                            "1",
                        ]
                    ),
                    0,
                )

            suite_dir = outputs_root / "suite-run-001"
            self.assertTrue((suite_dir / "results.json").exists())
            self.assertTrue((suite_dir / "results.csv").exists())
            self.assertTrue((suite_dir / "report.md").exists())
            self.assertTrue((outputs_root / "yolov8n-onnxruntime-cpu-run-001" / "results.json").exists())

            with (suite_dir / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(results["run"]["kind"], "benchmark_suite")
            self.assertEqual(results["summary"]["completed_rows"], 1)
            self.assertEqual(results["summary"]["skipped_rows"], 0)
            self.assertEqual(len(results["results"]), 1)
            self.assertEqual(results["results"][0]["status"], "completed")
            self.assertEqual(
                results["results"][0]["run_output_dir"],
                str(outputs_root / "yolov8n-onnxruntime-cpu-run-001"),
            )
            self.assertEqual(results["results"][0]["runtime_version"], "runtime.test")
            self.assertEqual(results["results"][0]["numpy_version"], "numpy.test")

            with (suite_dir / "report.md").open("r", encoding="utf-8") as handle:
                report = handle.read()

            self.assertIn("| yolov8n | onnxruntime | cpu | sync | 1 | completed | 0.1 | 0.2 | 0.3", report)
            self.assertNotIn("**", report)

    def test_benchmark_suite_dry_run_plans_onnxruntime_cuda_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"

            self.assertEqual(
                main(
                    [
                        "benchmark-suite",
                        "--config",
                        str(config),
                        "--data-dir",
                        str(tmp_path / "data"),
                        "--models-dir",
                        str(tmp_path / "models"),
                        "--outputs-root",
                        str(outputs_root),
                        "--model",
                        "yolov8n",
                        "--runtime",
                        "onnxruntime",
                        "--device",
                        "cuda",
                        "--mode",
                        "sync",
                        "--dry-run",
                    ]
                ),
                0,
            )

            with (outputs_root / "suite-run-001" / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(len(results["results"]), 1)
            self.assertEqual(results["results"][0]["status"], "planned")
            self.assertEqual(results["results"][0]["reason"], "dry run")

    def test_benchmark_suite_dry_run_plans_tensorrt_cuda_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"

            self.assertEqual(
                main(
                    [
                        "benchmark-suite",
                        "--config",
                        str(config),
                        "--data-dir",
                        str(tmp_path / "data"),
                        "--models-dir",
                        str(tmp_path / "models"),
                        "--outputs-root",
                        str(outputs_root),
                        "--model",
                        "yolov8n",
                        "--runtime",
                        "tensorrt",
                        "--device",
                        "cuda",
                        "--mode",
                        "sync",
                        "--dry-run",
                    ]
                ),
                0,
            )

            with (outputs_root / "suite-run-001" / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(len(results["results"]), 1)
            self.assertEqual(results["results"][0]["status"], "planned")
            self.assertEqual(results["results"][0]["reason"], "dry run")

    def test_benchmark_suite_dry_run_plans_yolov10n_cuda_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"

            self.assertEqual(
                main(
                    [
                        "benchmark-suite",
                        "--config",
                        str(config),
                        "--data-dir",
                        str(tmp_path / "data"),
                        "--models-dir",
                        str(tmp_path / "models"),
                        "--outputs-root",
                        str(outputs_root),
                        "--model",
                        "yolov10n",
                        "--device",
                        "cuda",
                        "--dry-run",
                    ]
                ),
                0,
            )

            with (outputs_root / "suite-run-001" / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(len(results["results"]), 10)
            self.assertTrue(all(row["status"] == "planned" for row in results["results"]))
            self.assertTrue(all(row["model"] == "yolov10n" for row in results["results"]))
            self.assertEqual(
                {(row["runtime"], row["mode"]) for row in results["results"]},
                {
                    ("onnxruntime", "sync"),
                    ("onnxruntime", "async"),
                    ("tensorrt", "sync"),
                    ("tensorrt", "async"),
                },
            )

    def test_benchmark_suite_progress_plain_writes_to_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            models_dir = tmp_path / "models"
            config = ROOT / "configs" / "detection_v1.yaml"
            artifact_path = models_dir / "artifacts" / "yolov8n" / "yolov8n.onnx"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")
            stdout = io.StringIO()
            stderr = io.StringIO()

            with patch("edgecvbench.cli.run_benchmark", side_effect=_fake_suite_benchmark), patch(
                "edgecvbench.cli.collect_system_metadata",
                return_value={"python": {"version": "test"}},
            ), redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(models_dir),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov8n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cpu",
                            "--mode",
                            "sync",
                            "--progress",
                            "plain",
                        ]
                    ),
                    0,
                )

            progress = stderr.getvalue()
            self.assertIn("[1/1] start yolov8n/onnxruntime/cpu/sync concurrency=1 status=running", progress)
            self.assertIn("[1/1] finish yolov8n/onnxruntime/cpu/sync concurrency=1 status=completed", progress)
            self.assertNotIn("start yolov8n/onnxruntime/cpu/sync", stdout.getvalue())
            self.assertTrue((outputs_root / "suite-run-001" / "results.json").exists())

    def test_benchmark_suite_progress_off_suppresses_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"
            stdout = io.StringIO()
            stderr = io.StringIO()

            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(tmp_path / "models"),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov10n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cuda",
                            "--mode",
                            "sync",
                            "--progress",
                            "off",
                            "--dry-run",
                        ]
                    ),
                    0,
                )

            self.assertEqual(stderr.getvalue(), "")
            self.assertIn("Wrote suite results:", stdout.getvalue())

    def test_benchmark_suite_progress_json_writes_json_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"
            stdout = io.StringIO()
            stderr = io.StringIO()

            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(tmp_path / "models"),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov10n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cuda",
                            "--mode",
                            "sync",
                            "--progress",
                            "json",
                            "--dry-run",
                        ]
                    ),
                    0,
                )

            events = [json.loads(line) for line in stderr.getvalue().splitlines()]
            self.assertEqual([event["event"] for event in events], ["start", "finish"])
            self.assertEqual([event["status"] for event in events], ["running", "planned"])
            for event in events:
                self.assertEqual(event["row_index"], 1)
                self.assertEqual(event["total_rows"], 1)
                self.assertEqual(event["model"], "yolov10n")
                self.assertEqual(event["runtime"], "onnxruntime")
                self.assertEqual(event["device"], "cuda")
                self.assertEqual(event["mode"], "sync")
                self.assertEqual(event["concurrency"], 1)
            self.assertNotIn('"event": "start"', stdout.getvalue())

    def test_benchmark_suite_progress_tqdm_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"
            stderr = io.StringIO()

            with patch("edgecvbench.suite.import_module", return_value=_FakeTqdmModule), redirect_stderr(stderr):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(tmp_path / "models"),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov10n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cuda",
                            "--mode",
                            "sync",
                            "--progress",
                            "tqdm",
                            "--dry-run",
                        ]
                    ),
                    0,
                )

            self.assertTrue((outputs_root / "suite-run-001" / "results.json").exists())

    def test_benchmark_suite_progress_tqdm_missing_dependency_is_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"
            stderr = io.StringIO()

            with patch("edgecvbench.suite.import_module", side_effect=ImportError), redirect_stderr(stderr):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(tmp_path / "models"),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov10n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cuda",
                            "--mode",
                            "sync",
                            "--progress",
                            "tqdm",
                            "--dry-run",
                        ]
                    ),
                    2,
                )

            self.assertIn(
                "tqdm progress requires: python -m pip install -e '.[progress]'",
                stderr.getvalue(),
            )

    def test_benchmark_suite_progress_tqdm_throttles_inner_updates(self) -> None:
        _FakeTqdm.instances = []
        row = {
            "model": "yolov10n",
            "runtime": "onnxruntime",
            "device": "cuda",
            "mode": "sync",
            "concurrency": 1,
        }

        with patch("edgecvbench.suite.import_module", return_value=_FakeTqdmModule):
            reporter = ProgressReporter("tqdm", total_rows=1, stream=io.StringIO())
            reporter.start_requests(row, total_requests=25)
            callback = reporter.request_callback()
            self.assertIsNotNone(callback)

            for _ in range(9):
                callback(1)
            inner_bar = _FakeTqdm.instances[-1]
            self.assertEqual(inner_bar.n, 0)

            callback(1)
            self.assertEqual(inner_bar.n, 10)

            for _ in range(5):
                callback(1)
            self.assertEqual(inner_bar.n, 10)

            reporter.finish_requests()
            self.assertEqual(inner_bar.n, 25)
            self.assertTrue(inner_bar.closed)
            reporter.close()

    def test_benchmark_suite_skips_unavailable_onnxruntime_cuda_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            models_dir = tmp_path / "models"
            config = ROOT / "configs" / "detection_v1.yaml"
            artifact_path = models_dir / "artifacts" / "yolov8n" / "yolov8n.onnx"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            with patch(
                "edgecvbench.suite.onnxruntime_cuda_unavailable_reason",
                return_value="CUDA provider unavailable for test",
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(models_dir),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov8n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cuda",
                            "--mode",
                            "sync",
                        ]
                    ),
                    0,
                )

            with (outputs_root / "suite-run-001" / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(len(results["results"]), 1)
            self.assertEqual(results["results"][0]["status"], "skipped")
            self.assertEqual(results["results"][0]["reason"], "CUDA provider unavailable for test")

    def test_benchmark_suite_skips_unavailable_tensorrt_cuda_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            models_dir = tmp_path / "models"
            config = ROOT / "configs" / "detection_v1.yaml"
            artifact_path = models_dir / "artifacts" / "yolov8n" / "yolov8n.engine"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-engine")

            with patch(
                "edgecvbench.suite.tensorrt_cuda_unavailable_reason",
                return_value="TensorRT unavailable for test",
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(models_dir),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov8n",
                            "--runtime",
                            "tensorrt",
                            "--device",
                            "cuda",
                            "--mode",
                            "sync",
                        ]
                    ),
                    0,
                )

            with (outputs_root / "suite-run-001" / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(len(results["results"]), 1)
            self.assertEqual(results["results"][0]["status"], "skipped")
            self.assertEqual(results["results"][0]["reason"], "TensorRT unavailable for test")

    def test_benchmark_suite_skips_unavailable_yolov10n_cuda_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            models_dir = tmp_path / "models"
            config = ROOT / "configs" / "detection_v1.yaml"
            artifact_path = models_dir / "artifacts" / "yolov10n" / "yolov10n.onnx"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            with patch(
                "edgecvbench.suite.onnxruntime_cuda_unavailable_reason",
                return_value="CUDA provider unavailable for yolov10n test",
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark-suite",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(tmp_path / "data"),
                            "--models-dir",
                            str(models_dir),
                            "--outputs-root",
                            str(outputs_root),
                            "--model",
                            "yolov10n",
                            "--runtime",
                            "onnxruntime",
                            "--device",
                            "cuda",
                            "--mode",
                            "sync",
                        ]
                    ),
                    0,
                )

            with (outputs_root / "suite-run-001" / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(len(results["results"]), 1)
            self.assertEqual(results["results"][0]["status"], "skipped")
            self.assertEqual(results["results"][0]["reason"], "CUDA provider unavailable for yolov10n test")

    def test_report_bolds_highest_numeric_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results_path = tmp_path / "results.json"
            payload = {
                "schema_version": 1,
                "run": {"kind": "benchmark_suite"},
                "summary": {
                    "model_count": 1,
                    "runtime_count": 2,
                    "matrix_rows": 2,
                    "planned_rows": 0,
                    "completed_rows": 2,
                    "skipped_rows": 0,
                    "failed_rows": 0,
                },
                "results": [
                    {
                        "model": "yolov8n",
                        "runtime": "openvino",
                        "device": "cpu",
                        "mode": "sync",
                        "concurrency": 1,
                        "status": "completed",
                        "AP": 0.4,
                        "AP50": 0.7,
                        "AP75": 0.5,
                        "APs": 0.2,
                        "APm": 0.3,
                        "APl": 0.6,
                        "latency_mean_ms": 10.0,
                        "throughput_fps": 20.0,
                    },
                    {
                        "model": "yolov8n",
                        "runtime": "onnxruntime",
                        "device": "cpu",
                        "mode": "sync",
                        "concurrency": 1,
                        "status": "completed",
                        "AP": 0.5,
                        "AP50": 0.7,
                        "AP75": 0.4,
                        "APs": 0.1,
                        "APm": 0.8,
                        "APl": 0.2,
                        "latency_mean_ms": 15.0,
                        "throughput_fps": 18.0,
                    },
                ],
            }
            with results_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)

            self.assertEqual(main(["report", "--results", str(results_path)]), 0)

            with (tmp_path / "report.md").open("r", encoding="utf-8") as handle:
                report = handle.read()

            self.assertIn("| yolov8n | openvino | cpu | sync | 1 | completed | 0.4 | 0.7 | **0.5**", report)
            self.assertIn("| yolov8n | onnxruntime | cpu | sync | 1 | completed | **0.5** | 0.7 | 0.4", report)
            self.assertIn("**10.0**", report)
            self.assertIn("**20.0**", report)


def _fake_suite_benchmark(config, **kwargs):
    output_dir = Path(kwargs["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = kwargs["selection"]
    return {
        "schema_version": 1,
        "run": {"kind": "benchmark"},
        "summary": {"matrix_rows": 1, "planned_rows": 0, "skipped_rows": 0},
        "results": [
            {
                "model": selection.model,
                "runtime": selection.runtime,
                "device": selection.device,
                "mode": selection.mode,
                "concurrency": selection.concurrency,
                "artifact": "onnx",
                "status": "completed",
                "reason": "",
                "AP": 0.1,
                "AP50": 0.2,
                "AP75": 0.3,
                "APs": 0.4,
                "APm": 0.5,
                "APl": 0.6,
                "latency_mean_ms": 1.0,
                "latency_median_ms": 1.0,
                "latency_p95_ms": 1.0,
                "latency_p99_ms": 1.0,
                "throughput_fps": 100.0,
                "preprocess_mean_ms": 0.1,
                "inference_mean_ms": 0.8,
                "postprocess_mean_ms": 0.1,
                "images_loaded": 1,
                "evaluation_images": 1,
                "iterations": 1,
                "detections": 1,
                "predictions_file": str(output_dir / "predictions.coco.json"),
                "python_version": "3.test",
                "runtime_version": "runtime.test",
                "numpy_version": "numpy.test",
                "opencv_version": "opencv.test",
                "pycocotools_version": "coco.test",
                "ultralytics_version": "ultra.test",
            }
        ],
    }


class _FakeTqdm:
    instances = []

    def __init__(self, *args, **kwargs):
        self.total = kwargs.get("total", 0)
        self.n = 0
        self.closed = False
        self.instances.append(self)

    def set_description(self, description):
        self.description = description

    def set_postfix(self, postfix, refresh=True):
        self.postfix = postfix
        self.refresh = refresh

    def update(self, count):
        self.n += count

    def close(self):
        self.closed = True


class _FakeTqdmModule:
    tqdm = _FakeTqdm


if __name__ == "__main__":
    unittest.main()
