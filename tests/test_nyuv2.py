import json
import tempfile
import unittest
from pathlib import Path

from edgecvbench import nyuv2
from edgecvbench.data import DatasetError, prepare_dataset


class NyuV2Tests(unittest.TestCase):
    def test_select_test_ids_sorts_and_checks_count(self):
        ids = nyuv2.select_test_ids(range(700, 700 + nyuv2.TEST_COUNT))
        self.assertEqual(len(ids), 654)
        with self.assertRaises(ValueError):
            nyuv2.select_test_ids(range(1, 100))
        with self.assertRaises(ValueError):  # out of range
            nyuv2.select_test_ids(range(900, 900 + nyuv2.TEST_COUNT))
        with self.assertRaises(ValueError):  # duplicates reduce the unique count
            nyuv2.select_test_ids([1] * nyuv2.TEST_COUNT)

    def test_strict_fails_when_missing_then_passes_when_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(DatasetError):
                prepare_dataset("nyuv2", root, strict=True)
            base = root / "nyuv2"
            ids = list(range(1, nyuv2.TEST_COUNT + 1))
            for sub in ("images", "depths"):
                (base / sub).mkdir(parents=True)
                for i in ids:
                    (base / sub / f"{i:04d}.png").touch()
            (base / "test_ids.json").write_text(json.dumps(ids))
            self.assertEqual(prepare_dataset("nyuv2", root, strict=True)["status"], "ready")
            (base / "depths" / "0001.png").unlink()
            with self.assertRaises(DatasetError):
                prepare_dataset("nyuv2", root, strict=True)


if __name__ == "__main__":
    unittest.main()
