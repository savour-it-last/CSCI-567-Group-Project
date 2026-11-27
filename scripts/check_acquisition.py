import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.datasets.dataset_downloader import DatasetDownloader
from src.experiments.multiple_choice import AccuracyColumns, AccuracyInputValidator
from src.models.model_downloader import ModelDownloader
from src.pipeline_runner import PipelineRunner


class AcquisitionChecks(unittest.TestCase):
    def fake_snapshot_download(
        self,
        *,
        repo_id: str,
        revision: str,
        local_dir: Path,
        allow_patterns: list[str],
    ) -> str:
        self.assertEqual(repo_id, "synthetic/model")
        self.assertEqual(revision, "synthetic-revision")
        self.assertEqual(allow_patterns, ["synthetic.txt"])
        local_dir.mkdir(parents=True)
        (local_dir / "synthetic.txt").write_text("synthetic", encoding="utf-8")
        return str(local_dir)

    def test_download_reuse_and_column_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.jsonl"
            rows = [
                {
                    "question": "A question",
                    "options": {"text": ["First", "Second"], "labels": ["A", "B"]},
                    "answer": "B",
                    "text": "A short text sample.",
                }
            ]
            source.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            config_path = root / "config.yaml"
            config_path.write_text(
                """
top_level_path: .
benchmarks: null
model_loading: null
paths:
  datasets: datasets
  full_models: models/full
run:
  model: synthetic
models:
  synthetic:
    source: synthetic/model
    revision: synthetic-revision
    folder: synthetic
    allow_patterns: [synthetic.txt]
datasets:
  synthetic:
    source: json
    subset: null
    revision: null
    folder: synthetic
    data_files:
      test: source.jsonl
    trust_remote_code: false
experiments:
  accuracy:
    datasets:
      synthetic:
        split: test
        columns:
          question: question
          choices: [options.text]
          answer: answer
          choice_labels: options.labels
  perplexity:
    dataset: synthetic
    split: test
    text_column: text
  inference:
    dataset: synthetic
    split: test
    text_column: text
""",
                encoding="utf-8",
            )
            config = PipelineRunner.read_config(config_path)
            runner = PipelineRunner(config, ModelDownloader(), DatasetDownloader())
            self.assertEqual(config.top_level_path, root.resolve())

            # Replace only the remote transfer; real local dataset I/O runs below.

            with patch(
                "src.models.model_downloader.snapshot_download",
                side_effect=self.fake_snapshot_download,
            ) as downloader:
                runner.download_model()
                with self.assertLogs(level="WARNING"):
                    runner.download_model()
                downloader.assert_called_once()

            runner.download_datasets()
            runner.validate_inputs()
            with patch(
                "src.datasets.dataset_downloader.load_dataset"
            ) as dataset_downloader:
                with self.assertLogs(level="WARNING"):
                    runner.download_datasets()
                dataset_downloader.assert_not_called()

            # Exercise the same CLI used on the node; existing data is reused.
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.pipeline_runner",
                    "--config",
                    str(config_path),
                    "--modules",
                    "datasets",
                    "verify",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            # An experiment's incorrect mapping must fail before any model call.
            config.experiments.accuracy.datasets[
                "synthetic"
            ].columns.question = "missing_column"
            with self.assertRaisesRegex(ValueError, "missing_column"):
                runner.validate_inputs()

    def test_dataset_selection_does_not_download_other_definitions(self) -> None:
        config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
        )
        config.run.datasets = []
        with patch("src.datasets.dataset_downloader.load_dataset") as download:
            runner = PipelineRunner(config, ModelDownloader(), DatasetDownloader())
            runner.download_datasets()
            runner.validate_inputs()
            download.assert_not_called()
        config.run.datasets = ["arc_challenge"]
        self.assertEqual(runner.dataset_names(), ["arc_challenge"])
        config.run.datasets = None
        self.assertEqual(set(runner.dataset_names()), set(config.datasets))

    def test_separate_choices_and_numeric_string_answer(self) -> None:
        columns = AccuracyColumns(
            question="goal",
            choices=["sol1", "sol2"],
            answer="label",
            choice_labels=None,
        )
        AccuracyInputValidator.validate(
            {"goal": "A question", "sol1": "First", "sol2": "Second", "label": "1"},
            columns,
        )


if __name__ == "__main__":
    unittest.main()
