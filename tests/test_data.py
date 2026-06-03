import json
import tempfile
import unittest
from pathlib import Path

from edgecvbench.data import DatasetError, prepare_dataset


class CocoDataPreparationTest(unittest.TestCase):
    def test_empty_cache_reports_missing_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare_dataset("coco2017", tmp)

        self.assertEqual(manifest["status"], "missing")
        self.assertIn("coco/val2017", manifest["missing"])
        self.assertIn("coco/annotations/instances_val2017.json", manifest["missing"])
        self.assertFalse(manifest["download"]["enabled"])

    def test_strict_mode_fails_when_layout_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DatasetError):
                prepare_dataset("coco2017", tmp, strict=True)

    def test_existing_coco_like_layout_reports_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "coco" / "val2017"
            annotation_dir = root / "coco" / "annotations"
            image_dir.mkdir(parents=True)
            annotation_dir.mkdir(parents=True)

            (image_dir / "000000000001.jpg").write_bytes(b"placeholder")
            annotations = {
                "images": [{"id": 1, "file_name": "000000000001.jpg"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1}],
                "categories": [{"id": 1, "name": "object"}],
            }
            with (annotation_dir / "instances_val2017.json").open("w", encoding="utf-8") as handle:
                json.dump(annotations, handle)

            manifest = prepare_dataset("coco2017", root, strict=True)

        self.assertEqual(manifest["status"], "ready")
        self.assertEqual(manifest["layout"]["images"]["image_count"], 1)
        self.assertTrue(manifest["layout"]["annotations"]["valid_json"])
        self.assertEqual(manifest["layout"]["annotations"]["image_count"], 1)


if __name__ == "__main__":
    unittest.main()

