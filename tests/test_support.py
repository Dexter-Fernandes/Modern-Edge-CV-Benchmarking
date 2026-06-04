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
                {
                    BenchmarkPath("yolov8n", "onnxruntime", "cpu", "sync"),
                    BenchmarkPath("yolov8n", "onnxruntime", "cpu", "async"),
                    BenchmarkPath("yolov8n", "onnxruntime", "cuda", "sync"),
                    BenchmarkPath("yolov8n", "onnxruntime", "cuda", "async"),
                    BenchmarkPath("yolov8n", "openvino", "cpu", "sync"),
                    BenchmarkPath("yolov8n", "openvino", "cpu", "async"),
                    BenchmarkPath("yolov8n", "tensorrt", "cuda", "sync"),
                    BenchmarkPath("yolov8n", "tensorrt", "cuda", "async"),
                }
            ),
        )

    def test_implemented_modes_are_registered_by_model_runtime_device(self) -> None:
        self.assertEqual(implemented_modes("yolov8n", "onnxruntime", "cpu"), {"sync", "async"})
        self.assertEqual(implemented_modes("yolov8n", "openvino", "cpu"), {"sync", "async"})
        self.assertEqual(implemented_modes("yolov8n", "onnxruntime", "cuda"), {"sync", "async"})
        self.assertEqual(implemented_modes("yolov8n", "tensorrt", "cuda"), {"sync", "async"})

    def test_is_implemented_path_checks_full_path(self) -> None:
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov8n", "onnxruntime", "cpu", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov8n", "onnxruntime", "cuda", "sync")))
        self.assertTrue(is_implemented_path(BenchmarkPath("yolov8n", "tensorrt", "cuda", "sync")))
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
            "benchmark path is not implemented for this model",
        )
        self.assertEqual(
            suite_unsupported_reason(
                {"model": "yolov8n", "runtime": "tensorrt", "device": "cpu", "mode": "sync"}
            ),
            "benchmark path is not implemented for this device",
        )


if __name__ == "__main__":
    unittest.main()
