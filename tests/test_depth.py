from pathlib import Path
import unittest

import numpy as np

from edgecvbench.config import expand_benchmark_matrix, load_config
from edgecvbench.models import expected_artifact_path
from edgecvbench.tasks import depth, get_task

ROOT = Path(__file__).resolve().parents[1]


def _gt() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.uniform(0.5, 5.0, depth.GT_SHAPE)


class DepthTaskTest(unittest.TestCase):
    def test_fit_recovers_known_affine_disparity(self) -> None:
        pred = np.random.default_rng(1).uniform(0.0, 10.0, 500)
        scale, shift, ok = depth.fit_scale_shift(pred, 0.25 * pred + 0.1)
        self.assertTrue(ok)
        self.assertAlmostEqual(scale, 0.25, places=9)
        self.assertAlmostEqual(shift, 0.1, places=9)

    def test_fit_failures_fall_back_to_constant(self) -> None:
        gt_disp = np.array([1.0, 2.0, 3.0])
        for pred in (np.array([3.0, 2.0, 1.0]), np.ones(3), np.ones(1)):  # negative scale, constant, tiny
            scale, shift, ok = depth.fit_scale_shift(pred, gt_disp[: len(pred)])
            self.assertFalse(ok)
            self.assertEqual(scale, 0.0)

    def test_perfect_affine_prediction_scores_perfectly(self) -> None:
        gt = _gt()
        m = depth.depth_metrics(3.0 / gt + 0.2, gt)
        self.assertTrue(m["fit_ok"])
        self.assertAlmostEqual(m["AbsRel"], 0.0, places=9)
        self.assertEqual(m["delta1"], 1.0)

    def test_absrel_and_delta1_on_crafted_case(self) -> None:
        gt = np.full(depth.GT_SHAPE, 2.0)
        gt[100:200, 100:300] = 1.0  # two depths so the disparity fit is non-degenerate
        pred = 1.0 / gt
        pred[300:340, 100:300] = 1.0 / 1.0  # these pixels have gt 2.0 but are predicted at 1.0
        m = depth.depth_metrics(pred, gt)
        mask = depth.valid_mask(gt)
        # Re-derive by hand from the returned fit: errors only live in the 40x200 patch.
        self.assertTrue(m["fit_ok"])
        self.assertGreater(m["AbsRel"], 0.0)
        self.assertLess(m["delta1"], 1.0)
        self.assertGreater(m["delta1"], 1.0 - 8000 / mask.sum() - 1e-9)

    def test_invalid_pixels_are_ignored(self) -> None:
        gt = _gt()
        pred = 1.0 / gt
        gt_bad = gt.copy()
        gt_bad[200:210, 200:210] = 0.0  # missing
        gt_bad[220:230, 200:210] = 12.0  # beyond 10 m
        pred_bad = pred.copy()
        pred_bad[200:210, 200:210] = 1e6  # garbage where GT is invalid
        pred_bad[220:230, 200:210] = -1e6
        m = depth.depth_metrics(pred_bad, gt_bad)
        self.assertAlmostEqual(m["AbsRel"], 0.0, places=9)
        self.assertFalse(depth.valid_mask(gt_bad)[205, 205])
        self.assertFalse(depth.valid_mask(gt_bad)[225, 205])

    def test_eigen_crop(self) -> None:
        mask = depth.valid_mask(np.ones(depth.GT_SHAPE))
        self.assertEqual(mask.sum(), (471 - 45) * (601 - 41))
        self.assertTrue(mask[45, 41] and mask[470, 600])
        self.assertFalse(mask[44, 100] or mask[471, 100] or mask[100, 40] or mask[100, 601])
        with self.assertRaises(ValueError):
            depth.valid_mask(np.ones((10, 10)))

    def test_postprocess_resizes_to_gt_resolution(self) -> None:
        out = depth.postprocess([np.ones((1, 518, 518), np.float32)], (480, 640))
        self.assertEqual(out[0]["pred"].shape, (480, 640))

    def test_registration_and_config(self) -> None:
        task = get_task("depth")
        self.assertEqual(task.metric_columns[:2], ("AbsRel", "delta1"))
        config = load_config(ROOT / "configs" / "depth_v1.yaml")
        self.assertEqual(config["task"], "depth")
        rows = expand_benchmark_matrix(config)
        self.assertTrue(all(r["status"] == "planned" for r in rows))
        model = config["models"][0]
        self.assertEqual(expected_artifact_path("m", model, "onnx"), Path("m/artifacts/depth-anything-v2-small/model.onnx"))


if __name__ == "__main__":
    unittest.main()
