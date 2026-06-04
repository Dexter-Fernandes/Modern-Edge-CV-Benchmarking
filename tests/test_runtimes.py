from threading import Barrier, Lock, Thread
from time import sleep
import unittest

from edgecvbench.runtimes import (
    OnnxRuntimeCudaAdapter,
    _tensorrt_engine_plan_bytes,
    onnxruntime_cuda_unavailable_reason,
    tensorrt_cuda_unavailable_reason,
)


class FakeOnnxRuntime:
    def __init__(self, providers):
        self._providers = providers

    def get_available_providers(self):
        return self._providers


class FakeCudaDriver:
    def __init__(self, *, device_count: int = 1, init_error: int = 0) -> None:
        self.device_count = device_count
        self.init_error = init_error

    def cuInit(self, flags):
        return (self.init_error,)

    def cuDeviceGetCount(self):
        return (0, self.device_count)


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

    def test_tensorrt_cuda_unavailable_without_tensorrt_bindings(self) -> None:
        reason = tensorrt_cuda_unavailable_reason(trt=None, cuda=FakeCudaDriver())

        self.assertIsNotNone(reason)
        self.assertIn("TensorRT Python bindings are required", reason)

    def test_tensorrt_cuda_unavailable_without_cuda_bindings(self) -> None:
        reason = tensorrt_cuda_unavailable_reason(trt=object(), cuda=None)

        self.assertIsNotNone(reason)
        self.assertIn("CUDA Python driver bindings are required", reason)

    def test_tensorrt_cuda_unavailable_without_cuda_device(self) -> None:
        reason = tensorrt_cuda_unavailable_reason(
            trt=object(),
            cuda=FakeCudaDriver(device_count=0),
        )

        self.assertIsNotNone(reason)
        self.assertIn("No NVIDIA CUDA device is available", reason)

    def test_tensorrt_cuda_available_with_bindings_and_cuda_device(self) -> None:
        reason = tensorrt_cuda_unavailable_reason(
            trt=object(),
            cuda=FakeCudaDriver(device_count=1),
        )

        self.assertIsNone(reason)

    def test_tensorrt_engine_plan_bytes_strips_ultralytics_metadata(self) -> None:
        metadata = b'{"description": "Ultralytics metadata"}'
        plan = b"serialized-tensorrt-plan"
        content = len(metadata).to_bytes(4, "little") + metadata + plan

        self.assertEqual(plan, _tensorrt_engine_plan_bytes(content))

    def test_tensorrt_engine_plan_bytes_preserves_raw_engine_content(self) -> None:
        content = b"raw-tensorrt-plan"

        self.assertEqual(content, _tensorrt_engine_plan_bytes(content))


if __name__ == "__main__":
    unittest.main()
