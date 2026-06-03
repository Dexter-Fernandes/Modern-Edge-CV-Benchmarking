import tempfile
import unittest
from pathlib import Path

from edgecvbench.config import load_config
from edgecvbench.models import (
    ModelError,
    expected_artifact_path,
    expected_weight_path,
    normalize_export_formats,
    prepare_models,
)


ROOT = Path(__file__).resolve().parents[1]


class ModelPreparationTest(unittest.TestCase):
    def test_empty_cache_reports_missing_weights_and_artifacts(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_models(config, tmp)

        self.assertEqual(manifest["status"], "missing")
        self.assertGreater(len(manifest["missing"]), 0)
        self.assertFalse(manifest["download"]["enabled"])
        self.assertEqual(manifest["export"]["formats"], [])

    def test_strict_mode_fails_when_cache_is_missing(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ModelError):
                prepare_models(config, tmp, strict=True)

    def test_complete_cache_reports_ready(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model in config["models"]:
                weight_path = expected_weight_path(root, model)
                weight_path.parent.mkdir(parents=True, exist_ok=True)
                weight_path.write_bytes(b"weights")

                for export_format in model["exports"]:
                    artifact_path = expected_artifact_path(root, model, export_format)
                    artifact_path.parent.mkdir(parents=True, exist_ok=True)
                    if export_format == "openvino":
                        artifact_path.mkdir(parents=True, exist_ok=True)
                        (artifact_path / "model.xml").write_text("<xml />", encoding="utf-8")
                    else:
                        artifact_path.write_bytes(b"artifact")

            manifest = prepare_models(config, root, strict=True)

        self.assertEqual(manifest["status"], "ready")
        self.assertEqual(manifest["missing"], [])
        self.assertEqual(len(manifest["models"]), 3)

    def test_export_format_normalization_expands_all_and_deduplicates(self) -> None:
        self.assertEqual(
            normalize_export_formats(["onnx", "all", "onnx"]),
            ["onnx", "openvino", "tensorrt"],
        )


if __name__ == "__main__":
    unittest.main()
