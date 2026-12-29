import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiment_reporting import (
    _dataset_figure,
    tee_output,
    write_dataset_report,
    write_run_report,
)


class ExperimentReportingTests(unittest.TestCase):
    def test_dataset_and_run_reports_are_written(self):
        metrics = [
            {
                "phase": "clean_training",
                "epoch": 1,
                "train_loss": 0.8,
                "train_accuracy": 0.7,
                "test_accuracy": 0.65,
                "epoch_seconds": 1.25,
            }
        ]
        summary = {
            "dataset": "example",
            "status": "completed",
            "model": "resnet18",
            "linear_pretraining_grad_clip": 1.0,
            "num_classes": 2,
            "train_samples": 8,
            "test_samples": 2,
            "image_shape": [3, 16, 20],
            "pretraining_test_accuracy_pct": 70.0,
            "clean_test_accuracy_pct": 65.0,
            "unlearnable_test_accuracy_pct": 45.0,
            "accuracy_drop_percentage_points": 20.0,
            "data_load_seconds": 0.5,
            "attack_generation_seconds": 1.0,
            "total_seconds": 5.0,
            "error": "",
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            dataset_dir = run_dir / "example"
            dataset_dir.mkdir()
            write_dataset_report(
                dataset_dir,
                {"dataset": "example", "seed": 1},
                metrics,
                summary,
            )
            write_run_report(run_dir, [summary])

            expected_files = (
                dataset_dir / "config.json",
                dataset_dir / "metrics.csv",
                dataset_dir / "metrics.json",
                dataset_dir / "metrics.html",
                dataset_dir / "summary.json",
                run_dir / "summary.csv",
                run_dir / "summary.json",
                run_dir / "comparison.html",
            )
            self.assertTrue(all(path.is_file() for path in expected_files))
            with (dataset_dir / "metrics.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                row = next(csv.DictReader(file))
            with (run_dir / "summary.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                summary_row = next(csv.DictReader(file))
            self.assertEqual(row["phase"], "clean_training")
            self.assertEqual(float(row["test_accuracy_pct"]), 65.0)
            self.assertEqual(float(summary_row["linear_pretraining_grad_clip"]), 1.0)
            self.assertEqual(
                json.loads((dataset_dir / "summary.json").read_text())["dataset"],
                "example",
            )

    def test_tee_output_writes_to_console_and_log(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "run.log"
            with tee_output(log_path):
                print("captured output")
            self.assertIn("captured output", log_path.read_text(encoding="utf-8"))

    def test_non_finite_metrics_are_written_as_null(self):
        metrics = [
            {
                "phase": "linear_pretraining",
                "epoch": 2,
                "train_loss": float("nan"),
                "train_accuracy": float("inf"),
                "test_accuracy": 0.1,
                "epoch_seconds": 1.0,
            }
        ]
        summary = {
            "dataset": "example",
            "status": "failed",
            "unlearnable_test_accuracy_pct": float("nan"),
            "error": "Non-finite training loss",
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_dir = Path(temporary_directory) / "example"
            dataset_dir.mkdir()
            write_dataset_report(dataset_dir, {}, metrics, summary)

            saved_metrics = json.loads(
                (dataset_dir / "metrics.json").read_text(encoding="utf-8")
            )
            saved_summary = json.loads(
                (dataset_dir / "summary.json").read_text(encoding="utf-8")
            )
            with (dataset_dir / "metrics.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                row = next(csv.DictReader(file))

            self.assertIsNone(saved_metrics[0]["train_loss"])
            self.assertIsNone(saved_metrics[0]["train_accuracy_pct"])
            self.assertIsNone(saved_summary["unlearnable_test_accuracy_pct"])
            self.assertEqual(row["train_loss"], "")
            self.assertEqual(row["train_accuracy_pct"], "")

    def test_plot_title_and_legend_have_separate_vertical_space(self):
        figure = _dataset_figure(
            "example",
            [],
            {"dataset": "example", "status": "failed", "error": "failed"},
        )

        self.assertEqual(figure.layout.margin.t, 155)
        self.assertEqual(figure.layout.title.y, 0.99)
        self.assertEqual(figure.layout.legend.y, 1.08)


if __name__ == "__main__":
    unittest.main()
