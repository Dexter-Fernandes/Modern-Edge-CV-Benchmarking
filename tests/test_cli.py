import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from edgecvbench.cli import main


ROOT = Path(__file__).resolve().parents[1]


class CliWorkflowTest(unittest.TestCase):
    def test_dry_run_workflow_writes_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            models_dir = tmp_path / "models"
            output_dir = tmp_path / "outputs" / "smoke"
            config = ROOT / "configs" / "detection_v1.yaml"

            self.assertEqual(
                main(["prepare-data", "--dataset", "coco2017", "--data-dir", str(data_dir)]),
                0,
            )
            self.assertEqual(
                main(["prepare-models", "--config", str(config), "--models-dir", str(models_dir)]),
                0,
            )

            with patch(
                "edgecvbench.cli.collect_system_metadata",
                return_value={"python": {"version": "test"}},
            ):
                self.assertEqual(
                    main(
                        [
                            "benchmark",
                            "--config",
                            str(config),
                            "--data-dir",
                            str(data_dir),
                            "--models-dir",
                            str(models_dir),
                            "--output-dir",
                            str(output_dir),
                            "--dry-run",
                        ]
                    ),
                    0,
                )

            self.assertTrue((data_dir / "dataset_manifest.json").exists())
            self.assertTrue((models_dir / "model_manifest.json").exists())
            self.assertTrue((output_dir / "results.json").exists())
            self.assertTrue((output_dir / "system.json").exists())
            self.assertFalse((output_dir / "benchmark_plan.json").exists())

            with (output_dir / "results.json").open("r", encoding="utf-8") as handle:
                results = json.load(handle)

            self.assertEqual(results["schema_version"], 1)
            self.assertEqual(results["run"]["kind"], "dry_run")
            self.assertEqual(len(results["results"]), 60)
            self.assertEqual(results["results"][0]["status"], "planned")
            self.assertEqual(results["results"][0]["AP"], "")

            self.assertEqual(main(["report", "--results", str(output_dir / "results.json")]), 0)
            self.assertTrue((output_dir / "results.csv").exists())
            self.assertTrue((output_dir / "report.md").exists())

            with (output_dir / "results.csv").open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 60)
            self.assertEqual(rows[0]["status"], "planned")


if __name__ == "__main__":
    unittest.main()

