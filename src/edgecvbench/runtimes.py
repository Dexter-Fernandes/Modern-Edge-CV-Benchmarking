from __future__ import annotations

from pathlib import Path
from typing import Any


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

