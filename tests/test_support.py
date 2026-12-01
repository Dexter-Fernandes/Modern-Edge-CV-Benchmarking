import unittest

from edgecvbench.support import (
    BenchmarkPath,
    IMPLEMENTED_BENCHMARK_PATHS,
    implemented_modes,
    is_implemented_path,
    suite_unsupported_reason,
)


class SupportRegistryTest(unittest.TestCase):
    def test_registry_lists_current_implemented_paths(self) -> None:
        self.assertEqual(
            IMPLEMENTED_BENCHMARK_PATHS,
            frozenset(
                BenchmarkPath(model, runtime, device, mode)
                for model in ("yolov8n", "yolov10n", "yolo26n", "rtdetr-l", "grounding-dino-tiny", "depth-anything-v2-small", "yolov8m")
                for runtime, device, mode in (
                    ("onnxruntime", "cpu", "sync"),
                    ("onnxruntime", "cpu", "async"),
                    ("onnxruntime", "cuda", "sync"),
                    ("onnxruntime", "cuda", "async"),
                    ("openvino", "cpu", "sync"),
                    ("openvino", "cpu", "async"),
                    ("tensorrt", "cuda", "sync"),
                    ("tensorrt", "cuda", "async"),
                    ("tensorrt_fp16", "cuda", "sync"),
                    ("tensorrt_fp16", "cuda", "async"),
                    ("openvino_int8", "cpu", "sync"),
                    ("openvino_int8", "cpu", "async"),
                    ("tensorrt_int8", "cuda", "sync"),
                    ("tensorrt_int8", "cuda", "async"),
                )
            ),
        )

    def test_implemented_modes_are_registered_by_model_runtime_device(self) -> None:
        for model in ("yolov8n", "yolov10n", "yolo26n", "rtdetr-l", "yolov8m"):
            with self.subTest(model=model):
                self.assertEqual(implemented_modes(model, "onnxruntime", "cpu"), {"sync", "async"})
                self.assertEqual(implemented_modes(model, "openvino", "cpu"), {"sync", "async"})
                self.assertEqual(implemented_modes(model, "onnxruntime", "cuda"), {"sync", "async"})
                self.assertEqual(implemented_modes(model, "tensorrt", "cuda"), {"sync", "async"})
                self.assertEqual(implemented_modes(model, "tensorrt_fp16", "cuda"), {"sync", "async"})
                self.assertEqual(implemented_modes(model, "openvino_int8", "cpu"), {"sync", "async"})
                self.assertEqual(implemented_modes(model, "tensorrt_int8", "cuda"), {"sync", "async"})

    def test_is_implemented_path_checks_full_path(self) -> None:
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov8n", "onnxruntime", "cpu", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov8n", "onnxruntime", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov8n", "tensorrt", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov10n", "onnxruntime", "cpu", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov10n", "onnxruntime", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov10n", "tensorrt", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolo26n", "onnxruntime", "cpu", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolo26n", "onnxruntime", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolo26n", "tensorrt", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("rtdetr-l", "onnxruntime", "cpu", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("rtdetr-l", "onnxruntime", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("rtdetr-l", "tensorrt", "cuda", "sync")))
        self.assertFalse(is_implemented_path(BenchmarkPath("yolov8n", "openvino", "cuda", "sync")))

    def test_suite_unsupported_reason_preserves_current_skip_reasons(self) -> None:
        self.assertIsNone(
            suite_unsupported_reason(
                {"model": "yolov8n", "runtime": "onnxruntime", "device": "cpu", "mode": "sync"}
            )
        )
        self.assertIsNone(
            suite_unsupported_reason(
                {"model": "yolov8n", "runtime": "onnxruntime", "device": "cuda", "mode": "sync"}
            )
        )
        self.assertEqual(
            suite_unsupported_reason(
                {"model": "yolov10n", "runtime": "onnxruntime", "device": "cpu", "mode": "sync"}
            ),
            None,
        )
        self.assertEqual(
            suite_unsupported_reason(
                {"model": "rtdetr-l", "runtime": "onnxruntime", "device": "cpu", "mode": "sync"}
            ),
            None,
        )
        self.assertEqual(
            suite_unsupported_reason(
                {"model": "yolo26n", "runtime": "onnxruntime", "device": "cpu", "mode": "sync"}
            ),
            None,
        )
        self.assertEqual(
            suite_unsupported_reason(
                {"model": "yolov8n", "runtime": "tensorrt", "device": "cpu", "mode": "sync"}
            ),
            "benchmark path is not implemented for this device",
        )


if __name__ == "__main__":
    unittest.main()
