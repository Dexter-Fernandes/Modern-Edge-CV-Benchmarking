import json
import tempfile
import unittest
from pathlib import Path

from edgecvbench.models import _validate_model_cache, load_params_m
from edgecvbench.reporting import RESULT_FIELDS, write_markdown_report

MODEL = {"id": "m", "display_name": "M", "weights": "m.pt", "exports": ["onnx"]}


class ParamsMTest(unittest.TestCase):
    def test_manifest_round_trip_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(load_params_m(root, "m"))
            self.assertIsNone(_validate_model_cache([MODEL], root)["models"][0]["params_m"])
            (root / "params.json").write_text(json.dumps({"m": {"params_m": 3.5, "method": "x"}}))
            self.assertEqual(load_params_m(root, "m"), 3.5)
            self.assertEqual(_validate_model_cache([MODEL], root)["models"][0]["params_m"], 3.5)
            self.assertIsNone(load_params_m(root, "other"))

    def test_report_shows_size_and_params_with_empty_cell(self):
        self.assertIn("params_m", RESULT_FIELDS)
        rows = [
            {"model": "a", "artifact_size_mb": 6.1, "params_m": 3.15},
            {"model": "b", "artifact_size_mb": 9.0, "params_m": ""},
        ]
        for extra in ({}, {"mIoU": 0.5}):  # detection-style and segmentation-style report
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "r.md"
                write_markdown_report(path, {"summary": {}, "run": {}}, [dict(r, **extra) for r in rows])
                lines = path.read_text().splitlines()
            header = next(l for l in lines if l.startswith("| Model"))
            self.assertIn("Size MB", header)
            self.assertIn("Params M", header)
            cells = [c.strip() for c in next(l for l in lines if l.startswith("| b ")).split("|")[1:-1]]
            self.assertEqual(cells[-1], "")
            self.assertEqual(cells[-2], "9.0")


if __name__ == "__main__":
    unittest.main()
