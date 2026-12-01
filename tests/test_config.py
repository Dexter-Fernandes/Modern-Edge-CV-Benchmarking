from pathlib import Path
import unittest

from edgecvbench.config import expand_benchmark_matrix, load_config, summarize_config


ROOT = Path(__file__).resolve().parents[1]


class DetectionV1ConfigTest(unittest.TestCase):
    def test_detection_config_loads_and_expands_matrix(self) -> None:
        config = load_config(ROOT / "configs" / "detection_v1.yaml")

        summary = summarize_config(config)
        matrix = expand_benchmark_matrix(config)

        self.assertEqual(summary["model_count"], 5)
        self.assertEqual(summary["runtime_count"], 6)
        self.assertEqual(summary["skipped_rows"], 0)
        self.assertEqual(len(matrix), 175)


if __name__ == "__main__":
    unittest.main()
