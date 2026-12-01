import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from edgecvbench.config import load_config
from edgecvbench.models import (
    ModelError,
    artifact_size_mb,
    expected_artifact_path,
    expected_weight_path,
    normalize_export_formats,
    prepare_models,
    select_models,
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
        self.assertEqual(len(manifest["models"]), 4)

    def test_export_format_normalization_expands_all_and_deduplicates(self) -> None:
        self.assertEqual(
            normalize_export_formats(["onnx", "all", "onnx"]),
            ["onnx", "openvino", "tensorrt", "tensorrt_fp16", "openvino_int8", "tensorrt_int8"],
        )

    def test_model_selection_limits_manifest_to_requested_models(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_models(config, tmp, model_ids=["yolov8n"])

        self.assertEqual(manifest["selected_models"], ["yolov8n"])
        self.assertEqual([model["id"] for model in manifest["models"]], ["yolov8n"])
        self.assertTrue(all(item.startswith("yolov8n:") for item in manifest["missing"]))

    def test_yolov10n_model_selection_reports_expected_artifacts(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_models(config, tmp, model_ids=["yolov10n"])

        self.assertEqual(manifest["selected_models"], ["yolov10n"])
        self.assertEqual([model["id"] for model in manifest["models"]], ["yolov10n"])
        self.assertEqual(
            manifest["missing"],
            [
                "yolov10n:weights/yolov10n.pt",
                "yolov10n:artifacts/yolov10n/yolov10n.onnx",
                "yolov10n:artifacts/yolov10n/openvino",
                "yolov10n:artifacts/yolov10n/yolov10n.engine",
                "yolov10n:artifacts/yolov10n/yolov10n-fp16.engine",
                "yolov10n:artifacts/yolov10n/openvino-int8",
                "yolov10n:artifacts/yolov10n/yolov10n-int8.engine",
            ],
        )

    def test_yolo26n_model_selection_reports_expected_artifacts(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_models(config, tmp, model_ids=["yolo26n"])

        self.assertEqual(manifest["selected_models"], ["yolo26n"])
        self.assertEqual([model["id"] for model in manifest["models"]], ["yolo26n"])
        self.assertEqual(
            manifest["missing"],
            [
                "yolo26n:weights/yolo26n.pt",
                "yolo26n:artifacts/yolo26n/yolo26n.onnx",
                "yolo26n:artifacts/yolo26n/openvino",
                "yolo26n:artifacts/yolo26n/yolo26n.engine",
                "yolo26n:artifacts/yolo26n/yolo26n-fp16.engine",
                "yolo26n:artifacts/yolo26n/openvino-int8",
                "yolo26n:artifacts/yolo26n/yolo26n-int8.engine",
            ],
        )

    def test_fp16_export_passes_half_and_uses_distinct_artifact(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        calls = []

        class FakeYolo:
            def __init__(self, weights: str) -> None:
                pass

            def export(self, **kwargs: object) -> str:
                calls.append(kwargs)
                Path("exported.engine").write_bytes(b"engine")
                return str(Path("exported.engine").resolve())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = expected_weight_path(root, config["models"][0])
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"weights")
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch("edgecvbench.models._load_ultralytics_class", return_value=FakeYolo):
                    prepare_models(
                        config,
                        root,
                        model_ids=["yolov8n"],
                        export_formats=["tensorrt", "tensorrt_fp16"],
                    )
            finally:
                os.chdir(previous)

            self.assertTrue((root / "artifacts" / "yolov8n" / "yolov8n.engine").exists())
            self.assertTrue((root / "artifacts" / "yolov8n" / "yolov8n-fp16.engine").exists())

        self.assertEqual([call.get("half", False) for call in calls], [False, True])

    def test_tensorrt_int8_export_passes_calibration_data(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        calls = []

        class FakeYolo:
            def __init__(self, weights: str) -> None:
                pass

            def export(self, **kwargs: object) -> str:
                calls.append(kwargs)
                Path("exported.engine").write_bytes(b"engine")
                return str(Path("exported.engine").resolve())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = expected_weight_path(root, config["models"][0])
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"weights")
            previous = Path.cwd()
            os.chdir(root)
            try:
                with mock.patch("edgecvbench.models._load_ultralytics_class", return_value=FakeYolo):
                    prepare_models(config, root, model_ids=["yolov8n"], export_formats=["tensorrt_int8"])
            finally:
                os.chdir(previous)

            self.assertTrue((root / "artifacts" / "yolov8n" / "yolov8n-int8.engine").exists())

        self.assertEqual(calls[0]["int8"], True)
        self.assertEqual(calls[0]["data"], "coco128.yaml")

    def test_openvino_int8_artifact_is_a_directory_next_to_fp32(self) -> None:
        model = {"id": "yolov8n"}
        self.assertEqual(expected_artifact_path("/m", model, "openvino_int8").as_posix(), "/m/artifacts/yolov8n/openvino-int8")

    def test_artifact_size_mb_sums_directory_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.bin").write_bytes(b"\0" * 1024 * 1024)
            (root / "sub").mkdir()
            (root / "sub" / "b.bin").write_bytes(b"\0" * 1024 * 1024)

            self.assertEqual(artifact_size_mb(root), 2.0)
            self.assertEqual(artifact_size_mb(root / "a.bin"), 1.0)

    def test_unknown_model_selection_fails(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        with self.assertRaises(ModelError):
            select_models(config, ["does-not-exist"])

    def test_strict_export_scope_only_requires_requested_artifacts(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")
        model = config["models"][0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight_path = expected_weight_path(root, model)
            weight_path.parent.mkdir(parents=True, exist_ok=True)
            weight_path.write_bytes(b"weights")
            onnx_path = expected_artifact_path(root, model, "onnx")
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            onnx_path.write_bytes(b"onnx")

            manifest = prepare_models(
                config,
                root,
                model_ids=["yolov8n"],
                export_formats=["onnx"],
                strict=True,
            )

        self.assertEqual(manifest["status"], "ready")
        self.assertEqual(manifest["required_exports"], ["onnx"])
        self.assertEqual(manifest["missing"], [])


if __name__ == "__main__":
    unittest.main()
