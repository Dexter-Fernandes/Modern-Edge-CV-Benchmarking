from __future__ import annotations

import json
from pathlib import Path
import struct
from threading import Lock, local
from typing import Any, Callable, Iterable


class RuntimeAdapterError(ValueError):
    """Raised when a runtime adapter cannot be created or executed."""


_UNSET = object()


def _as_named_inputs(input_names: list[str], inputs: Any) -> tuple[dict[str, Any], bool]:
    """Return (named inputs, was_dict). A bare array feeds the single/first input."""
    if isinstance(inputs, dict):
        return inputs, True
    return {input_names[0]: inputs}, False


def _named_outputs(output_names: list[str], outputs: list[Any], as_dict: bool) -> Any:
    """Dict-in gives dict-out keyed by output name; array-in keeps the legacy list."""
    return dict(zip(output_names, outputs)) if as_dict else outputs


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
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_name = self.input_names[0]

    def infer(self, inputs: Any) -> Any:
        feed, as_dict = _as_named_inputs(self.input_names, inputs)
        return _named_outputs(self.output_names, self.session.run(None, feed), as_dict)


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
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_name = self.input_names[0]
        self._lock = Lock()

    def infer(self, inputs: Any) -> Any:
        feed, as_dict = _as_named_inputs(self.input_names, inputs)
        with self._lock:
            outputs = self.session.run(None, feed)
        return _named_outputs(self.output_names, outputs, as_dict)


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


class TensorRTCudaAdapter:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise RuntimeAdapterError(f"Missing TensorRT engine artifact: {self.model_path}")

        unavailable_reason = tensorrt_cuda_unavailable_reason()
        if unavailable_reason is not None:
            raise RuntimeAdapterError(unavailable_reason)

        try:
            import numpy as np
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeAdapterError(
                "TensorRT, CUDA Python, and NumPy are required for the TensorRT CUDA path. "
                'Install the TensorRT extras with: pip install -e ".[tensorrt,vision,export]"'
            ) from exc

        cuda = _import_cuda_driver()
        self._np = np
        self._trt = trt
        self._cuda = cuda
        self._thread_state = local()

        try:
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(
                _tensorrt_engine_plan_bytes(self.model_path.read_bytes())
            )
        except Exception as exc:  # pragma: no cover - depends on TensorRT runtime state
            raise RuntimeAdapterError(
                "TensorRT engine could not be deserialized. "
                "Re-export the TensorRT artifact on this machine/GPU."
            ) from exc

        if self.engine is None:
            raise RuntimeAdapterError(
                "TensorRT engine could not be deserialized. "
                "Re-export the TensorRT artifact on this machine/GPU."
            )

        self._io = _TensorRTIO(self.engine, trt)
        if not self._io.input_names:
            raise RuntimeAdapterError("TensorRT engine does not expose input tensors.")
        if not self._io.output_names:
            raise RuntimeAdapterError("TensorRT engine does not expose output tensors.")

    def infer(self, inputs: Any) -> Any:
        named, as_dict = _as_named_inputs(self._io.input_names, inputs)
        arrays = {name: self._np.ascontiguousarray(array) for name, array in named.items()}
        missing = set(self._io.input_names) - set(arrays)
        if missing:
            raise RuntimeAdapterError(f"Missing TensorRT input tensors: {sorted(missing)}")
        resource = getattr(self._thread_state, "resource", None)
        if resource is None:
            resource = _TensorRTExecutionResource(self.engine, self._io, self._trt, self._cuda, self._np)
            self._thread_state.resource = resource
        return _named_outputs(self._io.output_names, resource.infer(arrays), as_dict)


class _TensorRTIO:
    def __init__(self, engine: Any, trt: Any) -> None:
        self.input_names = []
        self.output_names = []
        self.names = []
        self.index_by_name = {}
        self.dtype_by_name = {}
        self.uses_tensor_api = hasattr(engine, "num_io_tensors")

        if self.uses_tensor_api:
            for index in range(engine.num_io_tensors):
                name = engine.get_tensor_name(index)
                self.names.append(name)
                self.index_by_name[name] = index
                self.dtype_by_name[name] = trt.nptype(engine.get_tensor_dtype(name))
                if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
        else:
            for index in range(engine.num_bindings):
                name = engine.get_binding_name(index)
                self.names.append(name)
                self.index_by_name[name] = index
                self.dtype_by_name[name] = trt.nptype(engine.get_binding_dtype(index))
                if engine.binding_is_input(index):
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)

    @property
    def input_name(self) -> str:
        return self.input_names[0]


class _TensorRTExecutionResource:
    def __init__(self, engine: Any, io: _TensorRTIO, trt: Any, cuda: Any, np: Any) -> None:
        self.engine = engine
        self.io = io
        self.trt = trt
        self.cuda = cuda
        self.np = np
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeAdapterError("TensorRT execution context could not be created.")
        self.stream = _cuda_call(cuda, "cuStreamCreate", 0)
        self.device_buffers: dict[str, Any] = {}
        self.buffer_bytes: dict[str, int] = {}

    def infer(self, input_arrays: dict[str, Any]) -> list[Any]:
        for input_name in self.io.input_names:
            self._set_input_shape(input_name, tuple(input_arrays[input_name].shape))
        shapes = {name: self._shape(name) for name in self.io.names}

        host_outputs = []
        for name in self.io.names:
            dtype = self.io.dtype_by_name[name]
            if name in input_arrays:
                host_array = input_arrays[name].astype(dtype, copy=False)
                self._ensure_device_buffer(name, int(host_array.nbytes))
                _cuda_call(
                    self.cuda,
                    "cuMemcpyHtoDAsync",
                    self.device_buffers[name],
                    host_array.ctypes.data,
                    int(host_array.nbytes),
                    self.stream,
                )
                continue

            host_outputs.append(self.np.empty(shapes[name], dtype=dtype))
            self._ensure_device_buffer(name, int(host_outputs[-1].nbytes))

        if self.io.uses_tensor_api:
            for name in self.io.names:
                self.context.set_tensor_address(name, int(self.device_buffers[name]))
            ok = self.context.execute_async_v3(stream_handle=int(self.stream))
        else:
            bindings = [0] * len(self.io.names)
            for name in self.io.names:
                bindings[self.io.index_by_name[name]] = int(self.device_buffers[name])
            ok = self.context.execute_async_v2(bindings=bindings, stream_handle=int(self.stream))
        if not ok:
            raise RuntimeAdapterError("TensorRT inference execution failed.")

        for name, host_output in zip(self.io.output_names, host_outputs):
            _cuda_call(
                self.cuda,
                "cuMemcpyDtoHAsync",
                host_output.ctypes.data,
                self.device_buffers[name],
                int(host_output.nbytes),
                self.stream,
            )
        _cuda_call(self.cuda, "cuStreamSynchronize", self.stream)
        # FP16 engines can expose half-precision outputs; decode boxes in float32 like the FP32 rows.
        return [
            output.astype(self.np.float32) if output.dtype == self.np.float16 else output
            for output in host_outputs
        ]

    def _set_input_shape(self, input_name: str, shape: tuple[int, ...]) -> None:
        if self.io.uses_tensor_api:
            if hasattr(self.context, "set_input_shape"):
                ok = self.context.set_input_shape(input_name, shape)
            else:  # pragma: no cover - compatibility with older TensorRT 10 builds
                ok = self.context.set_binding_shape(self.io.index_by_name[input_name], shape)
        else:
            ok = self.context.set_binding_shape(self.io.index_by_name[input_name], shape)
        if ok is False:
            raise RuntimeAdapterError(f"TensorRT input shape could not be set: {shape}")

    def _shape(self, name: str) -> tuple[int, ...]:
        if self.io.uses_tensor_api:
            shape = tuple(self.context.get_tensor_shape(name))
        else:
            shape = tuple(self.context.get_binding_shape(self.io.index_by_name[name]))
        if any(dimension < 0 for dimension in shape):
            raise RuntimeAdapterError(f"TensorRT tensor has unresolved dynamic shape: {name} {shape}")
        return shape

    def _ensure_device_buffer(self, name: str, byte_count: int) -> None:
        if self.buffer_bytes.get(name, 0) >= byte_count:
            return
        self.device_buffers[name] = _cuda_call(self.cuda, "cuMemAlloc", byte_count)
        self.buffer_bytes[name] = byte_count


def tensorrt_cuda_unavailable_reason(
    trt: Any = _UNSET,
    cuda: Any = _UNSET,
) -> str | None:
    if trt is _UNSET:
        try:
            import tensorrt as trt
        except ImportError:
            return (
                "TensorRT Python bindings are required for the TensorRT CUDA path. "
                'Install the TensorRT extras with: pip install -e ".[tensorrt,vision,export]"'
            )
    elif trt is None:
        return (
            "TensorRT Python bindings are required for the TensorRT CUDA path. "
            'Install the TensorRT extras with: pip install -e ".[tensorrt,vision,export]"'
        )

    if cuda is _UNSET:
        try:
            cuda = _import_cuda_driver()
        except ImportError:
            return (
                "CUDA Python driver bindings are required for the TensorRT CUDA path. "
                'Install the TensorRT extras with: pip install -e ".[tensorrt,vision,export]"'
            )
    elif cuda is None:
        return (
            "CUDA Python driver bindings are required for the TensorRT CUDA path. "
            'Install the TensorRT extras with: pip install -e ".[tensorrt,vision,export]"'
        )

    try:
        _cuda_call(cuda, "cuInit", 0)
        device_count = _cuda_call(cuda, "cuDeviceGetCount")
    except Exception:
        return (
            "CUDA driver/runtime is unavailable for the TensorRT CUDA path. "
            "Check NVIDIA driver and container GPU access."
        )
    if int(device_count) < 1:
        return (
            "No NVIDIA CUDA device is available for the TensorRT CUDA path. "
            "Check NVIDIA driver and container GPU access."
        )
    return None


def _tensorrt_engine_plan_bytes(content: bytes) -> bytes:
    if len(content) < 4:
        return content

    metadata_size = struct.unpack("<I", content[:4])[0]
    metadata_end = 4 + metadata_size
    if metadata_size < 1 or metadata_end >= len(content):
        return content

    try:
        json.loads(content[4:metadata_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return content
    return content[metadata_end:]


def _import_cuda_driver() -> Any:
    try:
        from cuda import cuda
    except ImportError:
        try:
            from cuda.bindings import driver as cuda
        except ImportError as exc:
            raise ImportError("CUDA Python driver bindings are unavailable.") from exc
    return cuda


def _cuda_call(cuda: Any, name: str, *args: Any) -> Any:
    result = getattr(cuda, name)(*args)
    if isinstance(result, tuple):
        error = result[0]
        values = result[1:]
    else:
        error = result
        values = ()
    if _cuda_error_code(error) != 0:
        raise RuntimeAdapterError(f"CUDA driver call failed: {name} returned {error}")
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return values


def _cuda_error_code(error: Any) -> int:
    value = getattr(error, "value", error)
    return int(value)


class OpenVINOCPUAdapter:
    def __init__(self, model_path: str | Path, inference_precision_hint: str = "f32") -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise RuntimeAdapterError(
                "OpenVINO is required for the OpenVINO CPU path. "
                'Install the CPU extras with: pip install -e ".[cpu,vision]"'
            ) from exc

        self.model_path = Path(model_path)
        xml_path = _openvino_xml_path(self.model_path)

        # Pin precision: on BF16-capable CPUs OpenVINO otherwise silently runs BF16.
        self.inference_precision_hint = inference_precision_hint
        core = ov.Core()
        self.compiled_model = core.compile_model(
            str(xml_path), "CPU", {"INFERENCE_PRECISION_HINT": inference_precision_hint}
        )
        self.input_ports = list(self.compiled_model.inputs)
        self.input_port = self.input_ports[0]
        self.input_names = [_openvino_port_name(p, i) for i, p in enumerate(self.input_ports)]
        self.output_ports = list(self.compiled_model.outputs)
        self.output_names = [_openvino_port_name(p, i) for i, p in enumerate(self.output_ports)]
        # A port can carry several names (e.g. ONNX graph input plus an internal tensor name); accept any.
        self._ports_by_name = dict(zip(self.input_names, self.input_ports))
        for port in self.input_ports:
            self._ports_by_name.update({name: port for name in getattr(port, "names", ())})
        self._ov = ov

    def _feed(self, inputs: Any) -> tuple[dict[Any, Any], bool]:
        named, as_dict = _as_named_inputs(self.input_names, inputs)
        return {self._ports_by_name[name]: array for name, array in named.items()}, as_dict

    def infer(self, inputs: Any) -> Any:
        feed, as_dict = self._feed(inputs)
        outputs = self.compiled_model(feed)
        return _named_outputs(self.output_names, [outputs[port] for port in self.output_ports], as_dict)

    def infer_async(
        self,
        requests: Iterable[tuple[Any, Any]],
        *,
        jobs: int,
        callback: Callable[[Any, Any], None],
    ) -> None:
        queue = self._ov.AsyncInferQueue(self.compiled_model, jobs)

        def handle_complete(request: Any, packed: Any) -> None:
            userdata, as_dict = packed
            callback(userdata, _named_outputs(self.output_names, _copy_openvino_outputs(request), as_dict))

        queue.set_callback(handle_complete)
        for inputs, userdata in requests:
            feed, as_dict = self._feed(inputs)
            queue.start_async(feed, userdata=(userdata, as_dict))
        queue.wait_all()


def _openvino_port_name(port: Any, index: int) -> str:
    try:
        return port.get_any_name()
    except Exception:
        return str(index)


def _openvino_xml_path(model_path: Path) -> Path:
    if not model_path.exists():
        raise RuntimeAdapterError(f"Missing OpenVINO model artifact: {model_path}")

    if model_path.is_file():
        if model_path.suffix not in {".xml", ".onnx"}:  # OpenVINO's ONNX frontend reads .onnx directly
            raise RuntimeAdapterError(f"Expected an OpenVINO .xml or .onnx model file: {model_path}")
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
