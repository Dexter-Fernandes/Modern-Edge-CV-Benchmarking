import importlib.util
import unittest
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "efficientvit_sam_export", Path(__file__).parents[1] / "scripts/export/efficientvit_sam.py"
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def ann(i, image_id, w=40, h=40, crowd=0):
    return {"id": i, "image_id": image_id, "bbox": [0, 0, w, h], "iscrowd": crowd}


class SelectPromptsTest(unittest.TestCase):
    def test_filters_orders_and_caps(self):
        anns = [ann(5, 2), ann(1, 2, w=10), ann(2, 2, crowd=1), ann(3, 1), ann(4, 1), ann(6, 1), ann(7, 1)]
        got = mod.select_prompts(anns, n_images=2, per_image=2)
        self.assertEqual([(i, [a["id"] for a in al]) for i, al in got], [(1, [3, 4]), (2, [5])])

    def test_mask_iou(self):
        a = np.array([[1, 1], [0, 0]], bool)
        self.assertEqual(mod.mask_iou(a, a), 1.0)
        self.assertEqual(mod.mask_iou(~a & False, ~a & False), 1.0)
        self.assertAlmostEqual(mod.mask_iou(a, np.array([[1, 0], [0, 0]], bool)), 0.5)


if __name__ == "__main__":
    unittest.main()
