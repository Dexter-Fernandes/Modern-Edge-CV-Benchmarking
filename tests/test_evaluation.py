import json
import tempfile
import unittest
from pathlib import Path

from edgecvbench.evaluation import evaluate_coco_predictions


class CocoEvaluationTest(unittest.TestCase):
    def test_evaluates_coco_size_metrics_for_matching_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotation_dir = root / "data" / "coco" / "annotations"
            prediction_path = root / "predictions.coco.json"
            annotation_dir.mkdir(parents=True, exist_ok=True)

            annotations = {
                "info": {},
                "licenses": [],
                "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 20, "height": 20}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [9, 9, 2, 2],
                        "area": 4,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
            }
            predictions = [
                {
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [9, 9, 2, 2],
                    "score": 0.9,
                }
            ]

            with (annotation_dir / "instances_val2017.json").open("w", encoding="utf-8") as handle:
                json.dump(annotations, handle)
            with prediction_path.open("w", encoding="utf-8") as handle:
                json.dump(predictions, handle)

            metrics = evaluate_coco_predictions(root / "data", prediction_path, image_ids=[1])

            self.assertEqual(metrics["AP"], 1.0)
            self.assertEqual(metrics["AP50"], 1.0)
            self.assertEqual(metrics["AP75"], 1.0)
            self.assertEqual(metrics["APs"], 1.0)
            self.assertEqual(metrics["APm"], -1.0)
            self.assertEqual(metrics["APl"], -1.0)


if __name__ == "__main__":
    unittest.main()
