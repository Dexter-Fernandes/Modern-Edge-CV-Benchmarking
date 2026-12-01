import csv
import io
import json
import os
import sys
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
            self.assertEqual(len(results["results"]), 140)
            self.assertEqual(results["results"][0]["status"], "planned")
            self.assertEqual(results["results"][0]["AP"], "")

            self.assertEqual(main(["report", "--results", str(output_dir / "results.json")]), 0)
            self.assertTrue((output_dir / "results.csv").exists())
            self.assertTrue((output_dir / "report.md").exists())

            with (output_dir / "results.csv").open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 140)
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

            self.assertEqual(len(results["results"]), 20)
            self.assertTrue(all(row["status"] == "planned" for row in results["results"]))
            self.assertTrue(all(row["model"] == "yolov10n" for row in results["results"]))
            self.assertEqual(
                {(row["runtime"], row["mode"]) for row in results["results"]},
                {
                    ("onnxruntime", "sync"),
                    ("onnxruntime", "async"),
                    ("tensorrt", "sync"),
                    ("tensorrt", "async"),
                    ("tensorrt_fp16", "sync"),
                    ("tensorrt_fp16", "async"),
                    ("tensorrt_int8", "sync"),
                    ("tensorrt_int8", "async"),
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

    def test_benchmark_suite_progress_rich_is_accepted(self) -> None:
        _FakeLive.instances = []
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            config = ROOT / "configs" / "detection_v1.yaml"
            stdout = io.StringIO()
            stderr = io.StringIO()

            with patch(
                "edgecvbench.suite.import_module",
                side_effect=_fake_rich_import_module,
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
                            "rich",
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
            self.assertEqual(len(_FakeLive.instances), 1)
            self.assertTrue(_FakeLive.instances[0].started)
            self.assertTrue(_FakeLive.instances[0].stopped)
            self.assertEqual(stderr.getvalue(), "")
            self.assertIn("Wrote suite results:", stdout.getvalue())

    def test_benchmark_suite_progress_rich_missing_dependency_is_clear(self) -> None:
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
                            "rich",
                            "--dry-run",
                        ]
                    ),
                    2,
                )

            self.assertIn(
                "rich progress requires: python -m pip install -e '.[progress]'",
                stderr.getvalue(),
            )

    def test_benchmark_suite_progress_rich_throttles_inner_updates(self) -> None:
        _FakeProgress.instances = []
        row = {
            "model": "yolov10n",
            "runtime": "onnxruntime",
            "device": "cuda",
            "mode": "sync",
            "concurrency": 1,
        }

        with patch("edgecvbench.suite.import_module", side_effect=_fake_rich_import_module):
            reporter = ProgressReporter("rich", total_rows=1, rows=[row], stream=io.StringIO())
            reporter.start_requests(row, total_requests=25)
            callback = reporter.request_callback()
            self.assertIsNotNone(callback)

            request_progress = _FakeProgress.instances[-1]
            request_task = request_progress.tasks[0]
            for _ in range(9):
                callback(1)
            self.assertEqual(request_task.completed, 0)

            callback(1)
            self.assertEqual(request_task.completed, 10)

            for _ in range(5):
                callback(1)
            self.assertEqual(request_task.completed, 10)

            reporter.finish_requests()
            self.assertEqual(request_task.completed, 25)
            reporter.close()

    def test_benchmark_suite_progress_rich_table_only_includes_latest_five_terminal_rows(self) -> None:
        _FakeLive.instances = []
        _FakeProgress.instances = []
        rows = [
            {
                "model": "yolov10n",
                "runtime": "onnxruntime",
                "device": "cuda",
                "mode": "sync" if index == 1 else "async",
                "concurrency": index,
            }
            for index in range(1, 7)
        ]

        with patch("edgecvbench.suite.import_module", side_effect=_fake_rich_import_module):
            reporter = ProgressReporter("rich", total_rows=6, rows=rows, stream=io.StringIO())
            renderable = _FakeLive.instances[-1].renderable
            self.assertIsInstance(renderable[0], _FakeTable)
            self.assertIs(renderable[1], _FakeProgress.instances[0])
            self.assertIs(renderable[2], _FakeProgress.instances[1])

            reporter.emit("start", 1, 6, rows[0], "running")
            table = _FakeLive.instances[-1].renderable[0]
            self.assertEqual(table.rows, [])

            reporter.emit("finish", 1, 6, rows[0], "running", {**rows[0], "status": "running"})
            table = _FakeLive.instances[-1].renderable[0]
            self.assertEqual(table.rows, [])

            for row_index, row in enumerate(rows, start=1):
                planned_row = {
                    **row,
                    "status": "planned",
                    "AP": "",
                    "latency_mean_ms": "",
                    "throughput_fps": "",
                }
                reporter.emit("finish", row_index, 6, row, "planned", planned_row)

            table = _FakeLive.instances[-1].renderable[0]
            self.assertEqual(len(table.rows), 5)
            self.assertEqual([row[0] for row in table.rows], ["2", "3", "4", "5", "6"])
            self.assertTrue(all(row[6] == "planned" for row in table.rows))
            reporter.close()

    def test_benchmark_suite_progress_rich_uses_running_row_descriptions(self) -> None:
        _FakeProgress.instances = []
        row = {
            "model": "yolov8n",
            "runtime": "openvino",
            "device": "cpu",
            "mode": "async",
            "concurrency": 4,
        }

        with patch("edgecvbench.suite.import_module", side_effect=_fake_rich_import_module):
            reporter = ProgressReporter("rich", total_rows=1, rows=[row], stream=io.StringIO())
            reporter.emit("start", 1, 1, row, "running")
            suite_progress = _FakeProgress.instances[0]
            self.assertEqual(suite_progress.tasks[0].description, "yolov8n/openvino/cpu/async c=4")
            self.assertEqual(suite_progress.args[2].args, ("{task.completed:.0f}/{task.total:.0f} rows",))
            self.assertEqual(suite_progress.args[3].args, ("| elapsed",))
            self.assertIsInstance(suite_progress.args[4], _FakeColumn)
            self.assertEqual(suite_progress.args[5].args, ("| remaining",))
            self.assertIsInstance(suite_progress.args[6], _FakeColumn)

            reporter.start_requests(row, total_requests=25)
            request_progress = _FakeProgress.instances[1]
            self.assertEqual(
                request_progress.tasks[0].description,
                "yolov8n/openvino/cpu/async c=4",
            )
            self.assertEqual(
                request_progress.args[2].args,
                ("{task.completed:.0f}/{task.total:.0f} requests",),
            )
            self.assertEqual(request_progress.args[3].args, ("| elapsed",))
            self.assertIsInstance(request_progress.args[4], _FakeColumn)
            self.assertEqual(request_progress.args[5].args, ("| remaining",))
            self.assertIsInstance(request_progress.args[6], _FakeColumn)
            reporter.close()

    def test_benchmark_suite_progress_rich_closes_on_keyboard_interrupt(self) -> None:
        _FakeLive.instances = []
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs_root = tmp_path / "outputs"
            models_dir = tmp_path / "models"
            config = ROOT / "configs" / "detection_v1.yaml"
            artifact_path = models_dir / "artifacts" / "yolov8n" / "yolov8n.onnx"
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            with patch(
                "edgecvbench.suite.import_module",
                side_effect=_fake_rich_import_module,
            ), patch("edgecvbench.cli.run_benchmark", side_effect=KeyboardInterrupt), patch(
                "edgecvbench.cli.collect_system_metadata",
                return_value={"python": {"version": "test"}},
            ), self.assertRaises(KeyboardInterrupt):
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
                        "rich",
                    ]
                )

            self.assertEqual(len(_FakeLive.instances), 1)
            self.assertTrue(_FakeLive.instances[0].stopped)

    def test_benchmark_suite_progress_rich_summarizes_captured_stderr_after_close(self) -> None:
        _FakeLive.instances = []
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

            def fake_warning_benchmark(config, **kwargs):
                print("ORT warning: noisy provider message", file=sys.stderr)
                print("second warning line", file=sys.stderr)
                return _fake_suite_benchmark(config, **kwargs)

            with patch(
                "edgecvbench.suite.import_module",
                side_effect=_fake_rich_import_module,
            ), patch("edgecvbench.cli.run_benchmark", side_effect=fake_warning_benchmark), patch(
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
                            "rich",
                        ]
                    ),
                    0,
                )

            stderr_text = stderr.getvalue()
            self.assertIn("Suppressed backend stderr during Rich progress from 1 row(s).", stderr_text)
            self.assertIn("First warning: ORT warning: noisy provider message", stderr_text)
            self.assertNotIn("second warning line", stderr_text)
            self.assertTrue(_FakeLive.instances[0].stopped)
            self.assertIn("Wrote suite results:", stdout.getvalue())

    def test_benchmark_suite_progress_rich_captures_native_fd_stderr_and_redraws(self) -> None:
        _FakeLive.instances = []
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

            def fake_native_warning_benchmark(config, **kwargs):
                os.write(2, b"native ORT warning: provider chatter\n")
                return _fake_suite_benchmark(config, **kwargs)

            with patch(
                "edgecvbench.suite.import_module",
                side_effect=_fake_rich_import_module,
            ), patch("edgecvbench.cli.run_benchmark", side_effect=fake_native_warning_benchmark), patch(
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
                            "rich",
                        ]
                    ),
                    0,
                )

            stderr_text = stderr.getvalue()
            self.assertIn("Suppressed backend stderr during Rich progress from 1 row(s).", stderr_text)
            self.assertIn("First warning: native ORT warning: provider chatter", stderr_text)
            self.assertEqual(stderr_text.count("native ORT warning: provider chatter"), 1)
            self.assertTrue(_FakeLive.instances[0].stopped)
            self.assertTrue(any(refresh for _, refresh in _FakeLive.instances[0].updates))
            self.assertIn("Wrote suite results:", stdout.getvalue())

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


class _FakeConsole:
    def __init__(self, *args, **kwargs):
        self.file = kwargs.get("file")


class _FakeLive:
    instances = []

    def __init__(self, renderable, **kwargs):
        self.renderable = renderable
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.updates = []
        self.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def update(self, renderable, refresh=False):
        self.renderable = renderable
        self.updates.append((renderable, refresh))


class _FakeTask:
    def __init__(self, description, total):
        self.description = description
        self.total = total
        self.completed = 0
        self.visible = True


class _FakeProgress:
    instances = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.tasks = []
        self.instances.append(self)

    def add_task(self, description, total=0, visible=True):
        task = _FakeTask(description, total)
        task.visible = visible
        self.tasks.append(task)
        return len(self.tasks) - 1

    def update(self, task_id, advance=0, description=None, visible=None):
        task = self.tasks[task_id]
        task.completed += advance
        if description is not None:
            task.description = description
        if visible is not None:
            task.visible = visible

    def reset(self, task_id, total=None, completed=0, description=None, visible=True):
        task = self.tasks[task_id]
        task.total = total
        task.completed = completed
        if description is not None:
            task.description = description
        task.visible = visible


class _FakeColumn:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _FakeTable:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.columns = []
        self.rows = []

    def add_column(self, column):
        self.columns.append(column)

    def add_row(self, *values):
        self.rows.append(values)


def _fake_group(*items):
    return items


class _FakeRichConsoleModule:
    Console = _FakeConsole
    Group = staticmethod(_fake_group)


class _FakeRichLiveModule:
    Live = _FakeLive


class _FakeRichProgressModule:
    BarColumn = _FakeColumn
    Progress = _FakeProgress
    TaskProgressColumn = _FakeColumn
    TextColumn = _FakeColumn
    TimeElapsedColumn = _FakeColumn
    TimeRemainingColumn = _FakeColumn


class _FakeRichTableModule:
    Table = _FakeTable


def _fake_rich_import_module(name):
    modules = {
        "rich.console": _FakeRichConsoleModule,
        "rich.live": _FakeRichLiveModule,
        "rich.progress": _FakeRichProgressModule,
        "rich.table": _FakeRichTableModule,
    }
    if name not in modules:
        raise ImportError(name)
    return modules[name]


if __name__ == "__main__":
    unittest.main()
