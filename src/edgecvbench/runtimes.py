from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterable


class RuntimeAdapterError(ValueError):
    """Raised when a runtime adapter cannot be created or executed."""


class OnnxRuntimeCpuAdapter:
    def __init__(self, model_path: str | Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeAdapterError(
                "ONNX Runtime is required for the ONNX Runtime CPU path. "
                'Install the CPU extras with: pip install -e ".[cpu,vision]"'
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise RuntimeAdapterError(f"Missing ONNX model artifact: {self.model_path}")

        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, input_tensor: Any) -> list[Any]:
        return self.session.run(None, {self.input_name: input_tensor})


class OnnxRuntimeCudaAdapter:
    def __init__(self, model_path: str | Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeAdapterError(
                "ONNX Runtime GPU support is required for the ONNX Runtime CUDA path. "
                'Install the GPU extras with: pip install -e ".[gpu,vision]"'
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise RuntimeAdapterError(f"Missing ONNX model artifact: {self.model_path}")

        unavailable_reason = onnxruntime_cuda_unavailable_reason(ort)
        if unavailable_reason is not None:
            raise RuntimeAdapterError(unavailable_reason)
        _preload_onnxruntime_cuda_dependencies(ort)

        try:
            self.session = ort.InferenceSession(str(self.model_path), providers=["CUDAExecutionProvider"])
        except Exception as exc:  # pragma: no cover - depends on host CUDA/driver state
            raise RuntimeAdapterError(
                "ONNX Runtime CUDA Execution Provider could not initialize. "
                "Check NVIDIA driver, CUDA runtime, and container GPU access."
            ) from exc

        active_providers = set(self.session.get_providers())
        if "CUDAExecutionProvider" not in active_providers:
            raise RuntimeAdapterError(
                "ONNX Runtime session did not activate CUDAExecutionProvider. "
                f"Active providers: {', '.join(self.session.get_providers()) or 'none'}."
            )
        self.input_name = self.session.get_inputs()[0].name
        self._lock = Lock()

    def infer(self, input_tensor: Any) -> list[Any]:
        with self._lock:
            return self.session.run(None, {self.input_name: input_tensor})


def onnxruntime_cuda_unavailable_reason(ort: Any | None = None) -> str | None:
    if ort is None:
        try:
            import onnxruntime as ort
        except ImportError:
            return (
                "ONNX Runtime GPU support is required for the ONNX Runtime CUDA path. "
                'Install the GPU extras with: pip install -e ".[gpu,vision]"'
            )

    providers = set(ort.get_available_providers())
    if "CUDAExecutionProvider" not in providers:
        return (
            "ONNX Runtime CUDA Execution Provider is unavailable. "
            "Install onnxruntime-gpu and ensure NVIDIA/CUDA runtime access is available."
        )
    return None


def _preload_onnxruntime_cuda_dependencies(ort: Any) -> None:
    preload_dlls = getattr(ort, "preload_dlls", None)
    if preload_dlls is None:
        return

    try:
        preload_dlls()
    except Exception as exc:  # pragma: no cover - depends on local CUDA package state
        raise RuntimeAdapterError(
            "ONNX Runtime CUDA dependencies could not be preloaded. "
            "Install CUDA 12 and cuDNN 9 runtime libraries, or install the NVIDIA CUDA pip packages."
        ) from exc


class OpenVINOCPUAdapter:
    def __init__(self, model_path: str | Path) -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeAdapterError(
                "OpenVINO is required for the OpenVINO CPU path. "
                'Install the CPU extras with: pip install -e ".[cpu,vision]"'
            ) from exc

        self.model_path = Path(model_path)
        xml_path = _openvino_xml_path(self.model_path)

        core = ov.Core()
        self.compiled_model = core.compile_model(str(xml_path), "CPU")
        self.input_port = self.compiled_model.input(0)
        self.output_ports = list(self.compiled_model.outputs)
        self._ov = ov

    def infer(self, input_tensor: Any) -> list[Any]:
        outputs = self.compiled_model({self.input_port: input_tensor})
        return [outputs[port] for port in self.output_ports]

    def infer_async(
        self,
        requests: Iterable[tuple[Any, Any]],
        *,
        jobs: int,
        callback: Callable[[Any, list[Any]], None],
    ) -> None:
        queue = self._ov.AsyncInferQueue(self.compiled_model, jobs)

        def handle_complete(request: Any, userdata: Any) -> None:
            callback(userdata, _copy_openvino_outputs(request))

        queue.set_callback(handle_complete)
        for input_tensor, userdata in requests:
            queue.start_async({self.input_port: input_tensor}, userdata=userdata)
        queue.wait_all()


def _openvino_xml_path(model_path: Path) -> Path:
    if not model_path.exists():
        raise RuntimeAdapterError(f"Missing OpenVINO model artifact: {model_path}")

    if model_path.is_file():
        if model_path.suffix != ".xml":
            raise RuntimeAdapterError(f"Expected an OpenVINO .xml model file: {model_path}")
        return model_path

    xml_files = sorted(model_path.glob("*.xml"))
    if not xml_files:
        raise RuntimeAdapterError(f"OpenVINO artifact directory contains no .xml file: {model_path}")
    return xml_files[0]


def _copy_openvino_outputs(request: Any) -> list[Any]:
    outputs = []
    for tensor in request.output_tensors:
        outputs.append(tensor.data.copy())
    return outputs
