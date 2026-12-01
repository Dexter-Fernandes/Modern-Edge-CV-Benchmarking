import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from edgecvbench.benchmark import BenchmarkSelection, run_benchmark
from edgecvbench.config import expand_benchmark_matrix, load_config
from edgecvbench.models import artifact_paths, artifact_size_mb, expected_artifact_path
from edgecvbench.reporting import write_markdown_report
from edgecvbench.suite import suite_preflight_row
from edgecvbench import support
from edgecvbench.support import implemented_modes
from edgecvbench.tasks import get_task, load_task
from edgecvbench.tasks import promptable_segmentation as ps

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "segmentation_v1.yaml"

try:
    from PIL import Image
    from pycocotools import mask as mask_utils
except ImportError:  # pragma: no cover
    Image = mask_utils = None


_REGISTRY_SNAPSHOT = set()


def setUpModule():  # load_task registers paths globally; keep other test modules' registry checks clean
    _REGISTRY_SNAPSHOT.update(support.IMPLEMENTED_BENCHMARK_PATHS)


def tearDownModule():
    support.IMPLEMENTED_BENCHMARK_PATHS.intersection_update(_REGISTRY_SNAPSHOT)


class FakeEncoder:
    def infer(self, x):
        assert x.shape == (1, 3, 64, 64)  # bare array in, list out (single-input adapters)
        return [np.zeros((1, 256, 4, 4), np.float32)]


class FakeDecoder:
    """Dict in, dict out: predicts the left half of the image."""

    def __init__(self):
        self.calls = []

    def infer(self, feed):
        self.calls.append(feed)
        h, w = (int(v) for v in feed["orig_im_size"])
        masks = np.full((1, 1, h, w), -1.0, np.float32)
        masks[..., : w // 2] = 1.0
        return {"masks": masks, "iou_predictions": np.ones((1, 1), np.float32)}


def segmentation_config():
    config = load_config(CONFIG)
    config["execution"]["image_size"] = 64
    return config


def write_fake_coco(data_dir: Path, models_dir: Path, config) -> None:
    (data_dir / "coco" / "val2017").mkdir(parents=True)
    (data_dir / "coco" / "annotations").mkdir(parents=True)
    Image.fromarray(np.full((40, 80, 3), 128, np.uint8)).save(data_dir / "coco" / "val2017" / "000000000001.jpg")
    # box [0,0,40,40] = left half; polygon GT is the same left half, so a perfect prediction scores IoU 1.
    left = [0, 0, 40, 0, 40, 40, 0, 40]
    anns = [
        {"id": 1, "image_id": 1, "bbox": [0, 0, 40, 40], "iscrowd": 0, "area": 1600, "category_id": 1, "segmentation": [left]},
        {"id": 2, "image_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0, "area": 100, "category_id": 1, "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]]},
        {"id": 3, "image_id": 1, "bbox": [0, 0, 40, 40], "iscrowd": 1, "area": 1600, "category_id": 1, "segmentation": [left]},
    ]
    payload = {
        "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 80, "height": 40}],
        "annotations": anns,
        "categories": [{"id": 1, "name": "x"}],
    }
    (data_dir / "coco" / "annotations" / "instances_val2017.json").write_text(json.dumps(payload))
    model = config["models"][0]
    for stage, files in model["stages"].items():
        path = models_dir / "artifacts" / model["id"] / files["onnx"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 1024 * 1024)


class FakeLowResDecoder:
    """EfficientViT-SAM-style decoder: three inputs only, 256x256 logits, positive on the left half."""

    def __init__(self):
        self.calls = []

    def infer(self, feed):
        self.calls.append(feed)
        low = np.full((1, 1, 256, 256), -1.0, np.float32)
        low[..., :128] = 1.0
        return {"low_res_masks": low, "iou_predictions": np.ones((1, 1), np.float32)}


class PureLogicTest(unittest.TestCase):
    def test_lowres_postprocess_crops_padding_and_matches_torch(self):
        # 40x80 image, side 1024 -> content 512x1024 of the 1024 square: the bottom half is padding.
        low = np.random.default_rng(0).normal(size=(256, 256)).astype(np.float32)
        out = ps.lowres_to_original(low, (40, 80), 1024)
        self.assertEqual(out.shape, (40, 80))
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            return
        t = F.interpolate(torch.from_numpy(low)[None, None], (1024, 1024), mode="bilinear", align_corners=False)
        t = F.interpolate(t[..., :512, :1024], (40, 80), mode="bilinear", align_corners=False)[0, 0].numpy()
        self.assertLess(float(np.abs(out - t).max()), 1e-4)
        self.assertGreater(float(((out > 0) == (t > 0)).mean()), 0.999)

    def test_lowres_postprocess_content_region_only(self):
        low = np.zeros((256, 256), np.float32)
        low[:128] = 1.0  # top half of the square == the 512-row content of a 2:1 image; padding stays 0
        out = ps.lowres_to_original(low, (40, 80), 1024)
        self.assertTrue((out[:36] > 0.9).all())
    def test_size_buckets_use_coco_area_thresholds(self):
        self.assertEqual(
            [ps.size_bucket(a) for a in (0, 1023, 1024, 9215, 9216, 1e6)],
            ["small", "small", "medium", "medium", "large", "large"],
        )

    def test_miou_overall_and_by_size(self):
        scores = [("small", 0.5), ("small", 1.0), ("large", 0.2)]
        result = ps.summarize_ious(scores, n_images=2)
        self.assertEqual(result["mIoU"], round((0.5 + 1.0 + 0.2) / 3, 4))
        self.assertEqual(result["mIoU_small"], 0.75)
        self.assertEqual(result["mIoU_medium"], "")  # no boxes in the bucket
        self.assertEqual(result["mIoU_large"], 0.2)
        self.assertEqual((result["boxes_evaluated"], result["boxes_per_image"]), (3, 1.5))

    def test_score_predictions_looks_up_gt_by_annotation(self):
        gt = {7: ("gt7", 500.0), 8: ("gt8", 20000.0)}
        preds = [{"ann_id": 7, "segmentation": "p7"}, {"ann_id": 8, "segmentation": "p8"}]
        seen = []

        def fake_iou(dt, g, crowd):
            seen.append((dt[0], g[0]))
            return [[0.9 if g[0] == "gt7" else 0.1]]

        scores = ps.score_predictions(preds, gt.__getitem__, fake_iou)
        self.assertEqual(scores, [("small", 0.9), ("large", 0.1)])
        self.assertEqual(seen, [("p7", "gt7"), ("p8", "gt8")])

    def test_resize_and_pad(self):
        self.assertEqual(ps.resized_hw((480, 640), 1024), (768, 1024))
        out = ps.normalize_and_pad(np.full((2, 4, 3), 10, np.uint8), 6, (10, 10, 10), (2, 2, 2))
        self.assertEqual(out.shape, (1, 3, 6, 6))
        self.assertEqual(float(out[0, :, 1, 3].max()), 0.0)  # (10 - 10) / 2 inside the image
        out2 = ps.normalize_and_pad(np.full((2, 4, 3), 12, np.uint8), 6, (10, 10, 10), (2, 2, 2))
        self.assertTrue((out2[0, :, :2, :4] == 1.0).all())
        self.assertTrue((out2[0, :, 2:, :] == 0).all() and (out2[0, :, :, 4:] == 0).all())  # zero pad


class RegistrationAndConfigTest(unittest.TestCase):
    def test_task_registered_and_config_loads(self):
        self.assertEqual(get_task("promptable_segmentation").name, "promptable_segmentation")
        config = load_config(CONFIG)
        self.assertEqual(config["task"], "promptable_segmentation")
        load_task(config)
        rows = expand_benchmark_matrix(config)
        self.assertEqual(
            sorted((r["model"], r["runtime"], r["device"]) for r in rows),
            sorted(
                (m, r, d)
                for m in ("mobilesam", "efficientvit-sam-l0")
                for r, d in (("onnxruntime", "cpu"), ("onnxruntime", "cuda"), ("openvino", "cpu"), ("tensorrt_fp16", "cuda"))
            ),
        )
        self.assertEqual(
            {(r["model"], r["runtime"]) for r in rows if r["status"] == "skipped"}, {("efficientvit-sam-l0", "tensorrt_fp16")}
        )  # no TensorRT export declared for it

    def test_load_task_registers_configured_models(self):
        load_task(load_config(CONFIG))
        self.assertEqual(implemented_modes("mobilesam", "openvino", "cpu"), {"sync"})
        self.assertEqual(implemented_modes("mobilesam", "tensorrt_fp16", "cuda"), {"sync"})

    def test_two_graph_artifact(self):
        model = load_config(CONFIG)["models"][0]
        paths = artifact_paths("/m", model, "onnx")
        self.assertEqual(paths, {"encoder": Path("/m/artifacts/mobilesam/encoder.onnx"), "decoder": Path("/m/artifacts/mobilesam/decoder.onnx")})
        self.assertEqual(artifact_paths("/m", model, "tensorrt_fp16")["decoder"].name, "decoder-fp16.engine")
        self.assertEqual(expected_artifact_path("/m", model, "onnx"), Path("/m/artifacts/mobilesam"))
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for name, size in (("a", 1024 * 1024), ("b", 2 * 1024 * 1024)):
                (Path(tmp) / name).write_bytes(b"x" * size)
                files.append(Path(tmp) / name)
            self.assertEqual(artifact_size_mb(files), 3.0)

    def test_suite_skips_when_a_stage_file_is_missing(self):
        config = load_config(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(dry_run=False, models_dir=tmp)
            row = {r["runtime"] + r["device"]: r for r in expand_benchmark_matrix(config)}["openvinocpu"]
            result = suite_preflight_row(config, args, row)
        self.assertEqual(result["status"], "skipped")
        self.assertIn("encoder.onnx", result["reason"])


@unittest.skipIf(Image is None, "PIL/pycocotools unavailable")
class PipelineTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.config = segmentation_config()
        self.data, self.models, self.out = root / "data", root / "models", root / "out"
        write_fake_coco(self.data, self.models, self.config)

    def test_preprocess_keeps_only_qualifying_boxes(self):
        pre, _ = ps.model_functions(self.config["models"][0])
        payload, info = pre(self.data / "coco" / "val2017" / "000000000001.jpg", 64)
        self.assertEqual(info["ann_ids"], [1])  # ann 2 too small, ann 3 is crowd
        self.assertEqual(payload["image"].shape, (1, 3, 64, 64))
        self.assertEqual(payload["orig_hw"], (40, 80))
        coords, labels = payload["prompts"][0]
        # 80x40 image resized to 64x32: box [0,0,40,40] -> [0,0,32,32]
        np.testing.assert_allclose(coords[0], [[0, 0], [32, 32]])
        self.assertEqual(labels.tolist(), [[2, 3]])

    def test_adapter_stage_timings_and_decoder_dict_inputs(self):
        decoder = FakeDecoder()
        adapter = ps.PromptableSegmentationAdapter(FakeEncoder(), decoder)
        prompt = (np.zeros((1, 2, 2), np.float32), np.array([[2, 3]], np.float32))
        masks = adapter.infer({"image": np.zeros((1, 3, 64, 64), np.float32), "prompts": [prompt, prompt], "orig_hw": (40, 80)})
        self.assertEqual(len(masks), 2)
        self.assertEqual(masks[0].shape, (40, 80))
        self.assertEqual(set(decoder.calls[0]), {"image_embeddings", "point_coords", "point_labels", "mask_input", "has_mask_input", "orig_im_size"})
        stages = adapter.pop_stage_ms()
        self.assertEqual(set(stages), {"encoder_ms", "decoder_ms", "e2e_ms"})
        self.assertEqual(adapter.pop_stage_ms(), {})
        adapter.infer({"image": np.zeros((1, 3, 64, 64), np.float32), "prompts": [], "orig_hw": (40, 80)})
        self.assertEqual(set(adapter.pop_stage_ms()), {"encoder_ms", "e2e_ms"})  # no boxes, no decoder sample

    def test_decoder_io_from_config_drives_inputs_output_and_postprocess(self):
        cfg = {m["id"]: m for m in self.config["models"]}["efficientvit-sam-l0"]
        decoder = FakeLowResDecoder()
        adapter = ps.make_adapter(
            lambda path: FakeEncoder() if "encoder" in path.name else decoder,
            {"encoder": Path("encoder.onnx"), "decoder": Path("decoder.onnx")},
            cfg,
        )
        prompt = (np.zeros((1, 2, 2), np.float32), np.array([[2, 3]], np.float32))
        masks = adapter.infer({"image": np.zeros((1, 3, 64, 64), np.float32), "prompts": [prompt], "orig_hw": (40, 80)})
        self.assertEqual(set(decoder.calls[0]), {"image_embeddings", "point_coords", "point_labels"})
        self.assertEqual(masks[0].shape, (40, 80))
        self.assertTrue((masks[0][:, :38] > 0).all() and (masks[0][:, 42:] < 0).all())  # left half positive
        self.assertIn("decoder_ms", adapter.pop_stage_ms())

    def test_efficientvit_preprocess_uses_512_input_and_1024_prompt_frame(self):
        cfg = {m["id"]: m for m in self.config["models"]}["efficientvit-sam-l0"]
        pre, _ = ps.model_functions(cfg)
        payload, _ = pre(self.data / "coco" / "val2017" / "000000000001.jpg", 1024)
        self.assertEqual(payload["image"].shape, (1, 3, 512, 512))
        coords, _ = payload["prompts"][0]
        np.testing.assert_allclose(coords[0], [[0, 0], [512, 512]])  # 80x40 -> 1024x512 frame

    def test_mobilesam_config_defaults_unchanged_and_params_in_rows(self):
        cfg = {m["id"]: m for m in self.config["models"]}
        self.assertNotIn("decoder_io", cfg["mobilesam"])
        self.assertEqual(cfg["mobilesam"]["row_extra"]["params_m"], 10.130092)
        self.assertEqual(cfg["efficientvit-sam-l0"]["row_extra"]["params_m"], 34.792784)

    def test_run_benchmark_reports_miou_and_stage_columns(self):
        row = run_benchmark(
            self.config,
            data_dir=self.data,
            models_dir=self.models,
            output_dir=self.out,
            selection=BenchmarkSelection("mobilesam", "onnxruntime", "cpu", "sync"),
            max_images=1,
            warmup_iterations=1,
            measurement_iterations=3,
            session_factory=lambda path: FakeEncoder() if "encoder" in path.name else FakeDecoder(),
        )["results"][0]
        self.assertEqual(row["task"], "promptable_segmentation")
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["mIoU"], 1.0)  # fake decoder == GT polygon
        self.assertEqual((row["boxes_evaluated"], row["boxes_per_image"]), (1, 1.0))
        self.assertEqual(row["mIoU_large"], "")
        self.assertEqual(row["mIoU_medium"], 1.0)  # area 1600 is between 32^2 and 96^2
        self.assertEqual(row["artifact_size_mb"], 2.0)  # encoder + decoder
        for column in ("encoder_mean_ms", "decoder_mean_ms", "e2e_mean_ms"):
            self.assertGreaterEqual(row[column], 0)
        predictions = json.loads((self.out / "predictions.coco.json").read_text())
        self.assertEqual([(p["image_id"], p["ann_id"]) for p in predictions], [(1, 1)])

    def test_markdown_report_uses_segmentation_columns(self):
        row = {"model": "mobilesam", "runtime": "onnxruntime", "device": "cpu", "mode": "sync", "concurrency": 1,
               "status": "completed", "mIoU": 0.7, "encoder_mean_ms": 10.0, "decoder_mean_ms": 2.0, "e2e_mean_ms": 30.0,
               "artifact_size_mb": 42.4, "params_m": 10.13}
        path = Path(self._tmp.name) / "report.md"
        write_markdown_report(path, {"summary": {}, "run": {}}, [row])
        text = path.read_text()
        self.assertIn("| mIoU |", text)
        self.assertIn("Encoder ms/image", text)
        self.assertIn("Size MB", text)
        self.assertIn("Params M", text)
        self.assertIn("10.13", text)
        self.assertNotIn("AP50", text)


if __name__ == "__main__":
    unittest.main()
