from threading import Barrier, Lock, Thread
from time import sleep
import unittest

from edgecvbench.runtimes import OnnxRuntimeCudaAdapter, onnxruntime_cuda_unavailable_reason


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

    def test_onnxruntime_cuda_infer_serializes_session_run(self) -> None:
        class SlowSession:
            def __init__(self) -> None:
                self.active = 0
                self.max_active = 0
                self.lock = Lock()

            def run(self, output_names, inputs):
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                sleep(0.01)
                with self.lock:
                    self.active -= 1
                return ["ok"]

        session = SlowSession()
        adapter = OnnxRuntimeCudaAdapter.__new__(OnnxRuntimeCudaAdapter)
        adapter.session = session
        adapter.input_name = "images"
        adapter._lock = Lock()

        start = Barrier(8)

        def infer() -> None:
            start.wait()
            adapter.infer("tensor")

        threads = [Thread(target=infer) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(1, session.max_active)


if __name__ == "__main__":
    unittest.main()
