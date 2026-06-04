import unittest

from edgecvbench.runtimes import onnxruntime_cuda_unavailable_reason


class FakeOnnxRuntime:
    def __init__(self, providers):
        self._providers = providers

    def get_available_providers(self):
        return self._providers


class RuntimeAvailabilityTest(unittest.TestCase):
    def test_onnxruntime_cuda_unavailable_without_cuda_provider(self) -> None:
        reason = onnxruntime_cuda_unavailable_reason(
            FakeOnnxRuntime(["AzureExecutionProvider", "CPUExecutionProvider"])
        )

        self.assertIsNotNone(reason)
        self.assertIn("CUDA Execution Provider is unavailable", reason)

    def test_onnxruntime_cuda_available_with_cuda_provider(self) -> None:
        reason = onnxruntime_cuda_unavailable_reason(
            FakeOnnxRuntime(["CUDAExecutionProvider", "CPUExecutionProvider"])
        )

        self.assertIsNone(reason)


if __name__ == "__main__":
    unittest.main()
