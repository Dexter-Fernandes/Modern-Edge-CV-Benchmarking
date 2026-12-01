import json
import tempfile
import unittest
from pathlib import Path

from edgecvbench import detection
from edgecvbench.benchmark import BenchmarkSelection, run_benchmark
from edgecvbench.config import load_config
from edgecvbench.models import expected_artifact_path
from edgecvbench.reporting import RESULT_FIELDS


ROOT = Path(__file__).resolve().parents[1]


class FakeOnnxSession:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path

    def infer(self, input_tensor):
        output = detection.np.zeros((1, 84, 1), dtype=detection.np.float32)
        output[0, 0, 0] = 320
        output[0, 1, 0] = 320
        output[0, 2, 0] = 64
        output[0, 3, 0] = 64
        output[0, 4, 0] = 0.9
        return [output]


class FakeRuntimeAdapter(FakeOnnxSession):
    def infer_async(self, requests, *, jobs: int, callback) -> None:
        self.jobs = jobs
        for input_tensor, userdata in requests:
            callback(userdata, self.infer(input_tensor))


class FakeRTDETRAdapter(FakeRuntimeAdapter):
    def infer(self, input_tensor):
        output = detection.np.array(
            [
                [
                    [0.5, 0.5, 0.1, 0.1, 0.9, 0.0],
                ]
            ],
            dtype=detection.np.float32,
        )
        return [output]


class FakeYOLOEndToEndAdapter(FakeRuntimeAdapter):
    def infer(self, input_tensor):
        output = detection.np.array(
            [
                [
                    [288.0, 288.0, 352.0, 352.0, 0.9, 0.0],
                ]
            ],
            dtype=detection.np.float32,
        )
        return [output]


@unittest.skipIf(detection.cv2 is None or detection.np is None, "vision dependencies unavailable")
class BenchmarkVerticalSliceTest(unittest.TestCase):
    def test_yolov8n_onnxruntime_cpu_sync_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "onnx")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection("yolov8n", "onnxruntime", "cpu", "sync"),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=2,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["model"], "yolov8n")
            self.assertEqual(row["iterations"], 2)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["AP"], 1.0)
            self.assertIn("python_version", row)
            self.assertIn("runtime_version", row)
            self.assertIn("numpy_version", row)
            self.assertIn("opencv_version", row)
            self.assertIn("pycocotools_version", row)
            self.assertGreater(row["latency_mean_ms"], 0)
            self.assertTrue((output_dir / "predictions.coco.json").exists())

            with (output_dir / "predictions.coco.json").open("r", encoding="utf-8") as handle:
                predictions = json.load(handle)
            self.assertEqual(len(predictions), 1)
            self.assertEqual(predictions[0]["image_id"], 1)

    def test_yolov8n_onnxruntime_cpu_async_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "onnx")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection(
                    "yolov8n",
                    "onnxruntime",
                    "cpu",
                    "async",
                    concurrency=2,
                ),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=4,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["mode"], "async")
            self.assertEqual(row["concurrency"], 2)
            self.assertEqual(row["iterations"], 4)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["AP50"], 1.0)
            self.assertGreater(row["throughput_fps"], 0)
            self.assertTrue((output_dir / "predictions.coco.json").exists())

            with (output_dir / "predictions.coco.json").open("r", encoding="utf-8") as handle:
                predictions = json.load(handle)
            self.assertEqual(len(predictions), 1)

    def test_yolov8n_onnxruntime_cuda_sync_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "onnx")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection("yolov8n", "onnxruntime", "cuda", "sync"),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=2,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "onnxruntime")
            self.assertEqual(row["device"], "cuda")
            self.assertEqual(row["artifact"], "onnx")
            self.assertEqual(row["mode"], "sync")
            self.assertEqual(row["concurrency"], 1)
            self.assertEqual(row["iterations"], 2)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["AP"], 1.0)

    def test_yolov8n_onnxruntime_cuda_async_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "onnx")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection(
                    "yolov8n",
                    "onnxruntime",
                    "cuda",
                    "async",
                    concurrency=2,
                ),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=4,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "onnxruntime")
            self.assertEqual(row["device"], "cuda")
            self.assertEqual(row["mode"], "async")
            self.assertEqual(row["concurrency"], 2)
            self.assertEqual(row["iterations"], 4)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["AP50"], 1.0)
            self.assertGreater(row["throughput_fps"], 0)

    def test_yolov8n_tensorrt_cuda_sync_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "tensorrt")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-engine")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection("yolov8n", "tensorrt", "cuda", "sync"),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=2,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "tensorrt")
            self.assertEqual(row["device"], "cuda")
            self.assertEqual(row["artifact"], "tensorrt")
            self.assertEqual(row["mode"], "sync")
            self.assertEqual(row["concurrency"], 1)
            self.assertEqual(row["iterations"], 2)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["AP"], 1.0)

    def test_tensorrt_fp16_cuda_sync_records_runtime_and_artifact_size(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            _write_fake_coco_sample(data_dir)
            artifact_path = expected_artifact_path(models_dir, config["models"][0], "tensorrt_fp16")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"\0" * 1024 * 1024)

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=root / "outputs",
                selection=BenchmarkSelection("yolov8n", "tensorrt_fp16", "cuda", "sync"),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=2,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "tensorrt_fp16")
            self.assertEqual(row["artifact"], "tensorrt_fp16")
            self.assertEqual(row["artifact_size_mb"], 1.0)

    def test_tensorrt_int8_cuda_sync_records_runtime_and_artifact_size(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            _write_fake_coco_sample(data_dir)
            artifact_path = expected_artifact_path(models_dir, config["models"][0], "tensorrt_int8")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"\0" * 1024 * 1024)

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=root / "outputs",
                selection=BenchmarkSelection("yolov8n", "tensorrt_int8", "cuda", "sync"),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=2,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "tensorrt_int8")
            self.assertEqual(row["artifact"], "tensorrt_int8")
            self.assertEqual(row["artifact_size_mb"], 1.0)

    def test_yolov8n_tensorrt_cuda_async_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "tensorrt")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-engine")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection(
                    "yolov8n",
                    "tensorrt",
                    "cuda",
                    "async",
                    concurrency=2,
                ),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=4,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "tensorrt")
            self.assertEqual(row["device"], "cuda")
            self.assertEqual(row["artifact"], "tensorrt")
            self.assertEqual(row["mode"], "async")
            self.assertEqual(row["concurrency"], 2)
            self.assertEqual(row["iterations"], 4)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["AP50"], 1.0)
            self.assertGreater(row["throughput_fps"], 0)

    def test_yolov8n_openvino_cpu_sync_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "openvino")
            artifact_path.mkdir(parents=True, exist_ok=True)
            (artifact_path / "yolov8n.xml").write_text("<xml />", encoding="utf-8")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection("yolov8n", "openvino", "cpu", "sync"),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=2,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "openvino")
            self.assertEqual(row["artifact"], "openvino")
            self.assertEqual(row["mode"], "sync")
            self.assertEqual(row["concurrency"], 1)
            self.assertEqual(row["iterations"], 2)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["AP75"], 1.0)
            self.assertTrue((output_dir / "predictions.coco.json").exists())

    def test_yolov8n_openvino_cpu_async_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "openvino")
            artifact_path.mkdir(parents=True, exist_ok=True)
            (artifact_path / "yolov8n.xml").write_text("<xml />", encoding="utf-8")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection(
                    "yolov8n",
                    "openvino",
                    "cpu",
                    "async",
                    concurrency=2,
                ),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=4,
                session_factory=FakeRuntimeAdapter,
            )

            row = results["results"][0]
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["runtime"], "openvino")
            self.assertEqual(row["artifact"], "openvino")
            self.assertEqual(row["mode"], "async")
            self.assertEqual(row["concurrency"], 2)
            self.assertEqual(row["iterations"], 4)
            self.assertEqual(row["evaluation_images"], 1)
            self.assertEqual(row["detections"], 1)
            self.assertEqual(row["APs"], 1.0)
            self.assertGreater(row["throughput_fps"], 0)

    def test_yolov10n_supported_runtime_matrix_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        matrix = (
            ("onnxruntime", "cpu", "sync", 1, "onnx"),
            ("onnxruntime", "cpu", "async", 2, "onnx"),
            ("onnxruntime", "cuda", "sync", 1, "onnx"),
            ("onnxruntime", "cuda", "async", 2, "onnx"),
            ("openvino", "cpu", "sync", 1, "openvino"),
            ("openvino", "cpu", "async", 2, "openvino"),
            ("tensorrt", "cuda", "sync", 1, "tensorrt"),
            ("tensorrt", "cuda", "async", 2, "tensorrt"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            _write_fake_coco_sample(data_dir)
            model = _model_by_id(config, "yolov10n")
            _write_fake_artifacts(models_dir, model)

            for runtime, device, mode, concurrency, artifact in matrix:
                with self.subTest(runtime=runtime, device=device, mode=mode):
                    output_dir = root / "outputs" / f"{runtime}-{device}-{mode}"
                    results = run_benchmark(
                        config,
                        data_dir=data_dir,
                        models_dir=models_dir,
                        output_dir=output_dir,
                        selection=BenchmarkSelection(
                            "yolov10n",
                            runtime,
                            device,
                            mode,
                            concurrency=concurrency,
                        ),
                        max_images=1,
                        warmup_iterations=1,
                        measurement_iterations=2,
                        session_factory=FakeRuntimeAdapter,
                    )

                    row = results["results"][0]
                    self.assertEqual(row["status"], "completed")
                    self.assertEqual(row["model"], "yolov10n")
                    self.assertEqual(row["runtime"], runtime)
                    self.assertEqual(row["device"], device)
                    self.assertEqual(row["mode"], mode)
                    self.assertEqual(row["concurrency"], concurrency)
                    self.assertEqual(row["artifact"], artifact)
                    self.assertEqual(row["evaluation_images"], 1)
                    self.assertEqual(row["detections"], 1)
                    self.assertEqual(row["AP"], 1.0)
                    self.assertIn("YOLOv10n", results["run"]["note"])
                    self.assertTrue((output_dir / "predictions.coco.json").exists())

    def test_rtdetr_l_supported_runtime_matrix_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        matrix = (
            ("onnxruntime", "cpu", "sync", 1, "onnx"),
            ("onnxruntime", "cpu", "async", 2, "onnx"),
            ("onnxruntime", "cuda", "sync", 1, "onnx"),
            ("onnxruntime", "cuda", "async", 2, "onnx"),
            ("openvino", "cpu", "sync", 1, "openvino"),
            ("openvino", "cpu", "async", 2, "openvino"),
            ("tensorrt", "cuda", "sync", 1, "tensorrt"),
            ("tensorrt", "cuda", "async", 2, "tensorrt"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            _write_fake_coco_sample(data_dir)
            model = _model_by_id(config, "rtdetr-l")
            _write_fake_artifacts(models_dir, model)

            for runtime, device, mode, concurrency, artifact in matrix:
                with self.subTest(runtime=runtime, device=device, mode=mode):
                    output_dir = root / "outputs" / f"rtdetr-{runtime}-{device}-{mode}"
                    results = run_benchmark(
                        config,
                        data_dir=data_dir,
                        models_dir=models_dir,
                        output_dir=output_dir,
                        selection=BenchmarkSelection(
                            "rtdetr-l",
                            runtime,
                            device,
                            mode,
                            concurrency=concurrency,
                        ),
                        max_images=1,
                        warmup_iterations=1,
                        measurement_iterations=2,
                        session_factory=FakeRTDETRAdapter,
                    )

                    row = results["results"][0]
                    self.assertEqual(row["status"], "completed")
                    self.assertEqual(row["model"], "rtdetr-l")
                    self.assertEqual(row["runtime"], runtime)
                    self.assertEqual(row["device"], device)
                    self.assertEqual(row["mode"], mode)
                    self.assertEqual(row["concurrency"], concurrency)
                    self.assertEqual(row["artifact"], artifact)
                    self.assertEqual(row["evaluation_images"], 1)
                    self.assertEqual(row["detections"], 1)
                    self.assertEqual(row["AP"], 1.0)
                    self.assertIn("RT-DETR-L", results["run"]["note"])
                    self.assertTrue((output_dir / "predictions.coco.json").exists())

    def test_yolo26n_supported_runtime_matrix_with_fake_session(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        matrix = (
            ("onnxruntime", "cpu", "sync", 1, "onnx"),
            ("onnxruntime", "cpu", "async", 2, "onnx"),
            ("onnxruntime", "cuda", "sync", 1, "onnx"),
            ("onnxruntime", "cuda", "async", 2, "onnx"),
            ("openvino", "cpu", "sync", 1, "openvino"),
            ("openvino", "cpu", "async", 2, "openvino"),
            ("tensorrt", "cuda", "sync", 1, "tensorrt"),
            ("tensorrt", "cuda", "async", 2, "tensorrt"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            _write_fake_coco_sample(data_dir)
            model = _model_by_id(config, "yolo26n")
            _write_fake_artifacts(models_dir, model)

            for runtime, device, mode, concurrency, artifact in matrix:
                with self.subTest(runtime=runtime, device=device, mode=mode):
                    output_dir = root / "outputs" / f"yolo26n-{runtime}-{device}-{mode}"
                    results = run_benchmark(
                        config,
                        data_dir=data_dir,
                        models_dir=models_dir,
                        output_dir=output_dir,
                        selection=BenchmarkSelection(
                            "yolo26n",
                            runtime,
                            device,
                            mode,
                            concurrency=concurrency,
                        ),
                        max_images=1,
                        warmup_iterations=1,
                        measurement_iterations=2,
                        session_factory=FakeYOLOEndToEndAdapter,
                    )

                    row = results["results"][0]
                    self.assertEqual(row["status"], "completed")
                    self.assertEqual(row["model"], "yolo26n")
                    self.assertEqual(row["runtime"], runtime)
                    self.assertEqual(row["device"], device)
                    self.assertEqual(row["mode"], mode)
                    self.assertEqual(row["concurrency"], concurrency)
                    self.assertEqual(row["artifact"], artifact)
                    self.assertEqual(row["evaluation_images"], 1)
                    self.assertEqual(row["detections"], 1)
                    self.assertEqual(row["AP"], 1.0)
                    self.assertIn("YOLO26n", results["run"]["note"])
                    self.assertTrue((output_dir / "predictions.coco.json").exists())

    def test_sync_measurements_report_completed_requests_without_changing_schema(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        progress_counts = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "onnx")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection("yolov8n", "onnxruntime", "cpu", "sync"),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=3,
                session_factory=FakeRuntimeAdapter,
                progress_callback=progress_counts.append,
            )

            row = results["results"][0]
            self.assertEqual(progress_counts, [1, 1, 1])
            self.assertEqual(sum(progress_counts), 3)
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["iterations"], 3)
            self.assertEqual(row["AP"], 1.0)
            self.assertEqual(set(row), set(RESULT_FIELDS))

    def test_threaded_async_measurements_report_completed_requests(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        progress_counts = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "onnx")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-onnx")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection(
                    "yolov8n",
                    "onnxruntime",
                    "cpu",
                    "async",
                    concurrency=2,
                ),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=5,
                session_factory=FakeRuntimeAdapter,
                progress_callback=progress_counts.append,
            )

            row = results["results"][0]
            self.assertEqual(sum(progress_counts), 5)
            self.assertTrue(all(count >= 1 for count in progress_counts))
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["iterations"], 5)
            self.assertEqual(row["AP50"], 1.0)
            self.assertEqual(set(row), set(RESULT_FIELDS))

    def test_native_async_measurements_report_completed_requests(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        progress_counts = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            output_dir = root / "outputs"
            _write_fake_coco_sample(data_dir)
            model = config["models"][0]
            artifact_path = expected_artifact_path(models_dir, model, "openvino")
            artifact_path.mkdir(parents=True, exist_ok=True)
            (artifact_path / "yolov8n.xml").write_text("<xml />", encoding="utf-8")

            results = run_benchmark(
                config,
                data_dir=data_dir,
                models_dir=models_dir,
                output_dir=output_dir,
                selection=BenchmarkSelection(
                    "yolov8n",
                    "openvino",
                    "cpu",
                    "async",
                    concurrency=2,
                ),
                max_images=1,
                warmup_iterations=1,
                measurement_iterations=4,
                session_factory=FakeRuntimeAdapter,
                progress_callback=progress_counts.append,
            )

            row = results["results"][0]
            self.assertEqual(progress_counts, [1, 1, 1, 1])
            self.assertEqual(sum(progress_counts), 4)
            self.assertEqual(row["status"], "completed")
            self.assertEqual(row["iterations"], 4)
            self.assertEqual(row["APs"], 1.0)
            self.assertEqual(set(row), set(RESULT_FIELDS))


def _write_fake_coco_sample(data_dir: Path) -> None:
    image_dir = data_dir / "coco" / "val2017"
    annotation_dir = data_dir / "coco" / "annotations"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    image_name = "000000000001.jpg"
    image = detection.np.zeros((20, 20, 3), dtype=detection.np.uint8)
    detection.cv2.imwrite(str(image_dir / image_name), image)
    annotations = {
        "info": {},
        "licenses": [],
        "images": [{"id": 1, "file_name": image_name, "width": 20, "height": 20}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [9, 9, 2, 2],
                "area": 4,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
    }
    with (annotation_dir / "instances_val2017.json").open("w", encoding="utf-8") as handle:
        json.dump(annotations, handle)


def _model_by_id(config: dict, model_id: str) -> dict:
    for model in config["models"]:
        if model["id"] == model_id:
            return model
    raise AssertionError(f"Missing model in test config: {model_id}")


def _write_fake_artifacts(models_dir: Path, model: dict) -> None:
    for export_format in model["exports"]:
        artifact_path = expected_artifact_path(models_dir, model, export_format)
        if export_format == "openvino":
            artifact_path.mkdir(parents=True, exist_ok=True)
            (artifact_path / f"{model['id']}.xml").write_text("<xml />", encoding="utf-8")
        else:
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_bytes(b"fake-artifact")


if __name__ == "__main__":
    unittest.main()
