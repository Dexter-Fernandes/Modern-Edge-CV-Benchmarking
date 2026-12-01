import unittest

import numpy as np

from edgecvbench.sam_prompts import box_to_onnx_prompt, mask_iou, select_prompts, xywh_to_xyxy


def ann(i, img, bbox, crowd=0):
    return {"id": i, "image_id": img, "bbox": bbox, "iscrowd": crowd}


class SamPromptsTest(unittest.TestCase):
    def test_select_prompts_rule(self):
        anns = [
            ann(5, 2, [0, 0, 40, 40]),
            ann(1, 2, [0, 0, 10, 40]),  # too small
            ann(2, 2, [0, 0, 50, 50], crowd=1),  # crowd
            ann(9, 1, [0, 0, 33, 33]),
            ann(3, 1, [0, 0, 64, 64]),
            ann(4, 3, [0, 0, 5, 5]),  # image 3 has nothing usable
            ann(6, 1, [0, 0, 64, 64]),
            ann(7, 1, [0, 0, 64, 64]),
        ]
        got = select_prompts(anns, n_images=5, per_image=3)
        self.assertEqual([(i, [a["id"] for a in b]) for i, b in got], [(1, [3, 6, 7]), (2, [5])])
        self.assertEqual(len(select_prompts(anns, n_images=1)), 1)

    def test_box_to_onnx_prompt(self):
        coords, labels = box_to_onnx_prompt(xywh_to_xyxy([10, 20, 30, 40]), (512, 256))
        np.testing.assert_allclose(coords, [[[20, 40], [80, 120]]])
        # non-square, non-divisible: 427x640 -> new_h = int(683.7) = 683, per-axis scale
        c2, _ = box_to_onnx_prompt([0, 0, 640, 427], (427, 640))
        np.testing.assert_allclose(c2, [[[0, 0], [1024, 683]]], atol=1e-3)
        self.assertEqual(labels.tolist(), [[2, 3]])
        self.assertEqual(coords.dtype, np.float32)

    def test_mask_iou(self):
        a = np.array([[1, 1], [0, 0]], bool)
        b = np.array([[1, 0], [0, 0]], bool)
        self.assertEqual(mask_iou(a, b), 0.5)
        self.assertEqual(mask_iou(~a & ~a & False, a & False), 1.0)


if __name__ == "__main__":
    unittest.main()
