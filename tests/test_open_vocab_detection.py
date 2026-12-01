from pathlib import Path
import unittest

import numpy as np

from edgecvbench.config import expand_benchmark_matrix, load_config
from edgecvbench.detection import COCO80_TO_91, ScaleFillInfo
from edgecvbench.models import expected_artifact_path
from edgecvbench.tasks import get_task
from edgecvbench.tasks.open_vocab_detection import (
    GroundingDinoPrompt,
    load_prompt,
    postprocess_grounding_dino,
)

ROOT = Path(__file__).resolve().parents[1]
# 3 classes: tokens [1,2), [2,4), [4,5); token 5 is the last dot; 6 tokens total.
PROMPT = GroundingDinoPrompt(6, 800, (0, 0, 0), (1, 1, 1), ((1, 2), (2, 4), (4, 5)))
INFO = ScaleFillInfo(original_width=200, original_height=100, input_size=800)


def run(logits, boxes, **kwargs):
    args = dict(confidence_threshold=0.5, iou_threshold=0.7, max_detections=10, prompt=PROMPT)
    args.update(kwargs)
    return postprocess_grounding_dino([np.asarray([logits], np.float32), np.asarray([boxes], np.float32)], INFO, **args)


class PostprocessTest(unittest.TestCase):
    def test_span_max_box_conversion_and_category(self):
        logits = [[-9, -9, 4, -9, -9, -9, -np.inf, -np.inf]]  # token 2 high: second token of class 1's span
        dets = run(logits, [[0.5, 0.5, 0.5, 0.2]])
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["category_id"], COCO80_TO_91[1])
        self.assertAlmostEqual(dets[0]["score"], 1 / (1 + np.exp(-4)), places=5)
        # cx=.5,w=.5 -> x 50..150 of 200 ; cy=.5,h=.2 -> y 40..60 of 100
        self.assertEqual([round(v, 3) for v in dets[0]["bbox"]], [50.0, 40.0, 100.0, 20.0])

    def test_dot_and_cls_tokens_do_not_score(self):
        # high logit only on [CLS] (0) and the dot (5): no class owns them
        self.assertEqual(run([[9, -9, -9, -9, -9, 9, -np.inf]], [[0.5, 0.5, 0.1, 0.1]]), [])

    def test_threshold_split_and_topk(self):
        logits = [[-9, 3, -9, -9, -9, -9], [-9, -9, -9, -9, 0.2, -9]]  # ~0.95 class0, ~0.55 class2
        boxes = [[0.5, 0.5, 0.1, 0.1]] * 2
        self.assertEqual(len(run(logits, boxes, confidence_threshold=0.5)), 2)
        self.assertEqual(len(run(logits, boxes, confidence_threshold=0.9)), 1)
        self.assertEqual(len(run(logits, boxes, confidence_threshold=1e-6)), 6)  # 2 queries x 3 classes
        top = run(logits, boxes, confidence_threshold=1e-6, max_detections=1)
        self.assertEqual([d["category_id"] for d in top], [COCO80_TO_91[0]])

    def test_boxes_clipped_to_image(self):
        dets = run([[-9, 5, -9, -9, -9, -9]], [[0.95, 0.5, 0.4, 0.2]])
        x, _, w, _ = dets[0]["bbox"]
        self.assertAlmostEqual(x + w, 200.0)

    def test_dict_outputs(self):
        out = {"logits": np.asarray([[[-9, 5, -9, -9, -9, -9]]], np.float32), "pred_boxes": np.asarray([[[0.5, 0.5, 0.1, 0.1]]], np.float32)}
        dets = postprocess_grounding_dino(out, INFO, confidence_threshold=0.5, iou_threshold=0.7, max_detections=5, prompt=PROMPT)
        self.assertEqual(len(dets), 1)


class RegistrationTest(unittest.TestCase):
    def test_prompt_file_has_80_classes(self):
        prompt = load_prompt()
        self.assertEqual(len(prompt.class_token_spans), 80)
        self.assertEqual(prompt.num_tokens, 195)

    def test_task_registered_and_dispatches_by_family(self):
        task = get_task("open_vocab_detection")
        pre_g, post_g = task.model_functions({"id": "g", "family": "grounding_dino"})
        pre_y, _ = task.model_functions({"id": "y", "family": "yolo"})
        self.assertEqual(pre_g.func.__name__, "preprocess_grounding_dino")
        self.assertEqual(pre_y.__name__, "preprocess_image")

    def test_config_loads_with_baselines_and_artifact_override(self):
        config = load_config(ROOT / "configs" / "open_vocab_v1.yaml")
        self.assertEqual(config["task"], "open_vocab_detection")
        self.assertEqual([m["id"] for m in config["models"]], ["yolov8n", "yolo26n", "grounding-dino-tiny"])
        gd = config["models"][2]
        self.assertTrue(str(expected_artifact_path("m", gd, "onnx")).endswith("grounding-dino-tiny/grounding_dino_tiny_800.onnx"))
        rows = [r for r in expand_benchmark_matrix(config) if r["model"] == "grounding-dino-tiny"]
        self.assertTrue(any(r["runtime"] == "tensorrt" and r["status"] == "skipped" for r in rows))
        self.assertTrue(any(r["runtime"] == "onnxruntime" and r["status"] == "planned" for r in rows))


if __name__ == "__main__":
    unittest.main()
