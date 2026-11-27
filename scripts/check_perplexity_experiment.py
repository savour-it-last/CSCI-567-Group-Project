import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import yaml
from datasets import Dataset, DatasetDict
from pydantic import ValidationError

from base import BaseModelRunner, TokenUsage
from scripts.check_accuracy_experiment import ObserverFixture
from src.datasets.dataset_downloader import DatasetDownloader
from src.experiments.perplexity import PerplexityEntryBuilder, PerplexityExecutionConfig
from src.model_runners.likelihood import LikelihoodOutput, TokenLikelihoodInput
from src.models.base import ModelBundle
from src.models.benchmark import RunIdentity
from src.models.model_downloader import ModelDownloader
from src.pipeline_runner import PerplexityPipelineRunner, PipelineRunner


class WindowScoringFixture(BaseModelRunner):
    def __init__(self, path: Path, fail_on: int | None = None) -> None:
        self.path, self.fail_on = path, fail_on
        self.calls: list[TokenLikelihoodInput] = []
        self.expected_saved = 0

    def run(
        self, model: Any, input_data: Any, token_usage: TokenUsage
    ) -> LikelihoodOutput:
        if not isinstance(input_data, TokenLikelihoodInput):
            raise TypeError("Expected token likelihood input")
        with self.path.open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == self.expected_saved
        self.calls.append(input_data)
        if self.fail_on == len(self.calls):
            raise RuntimeError("synthetic window failure")
        count = len(input_data.continuation_tokens)
        self.expected_saved += 1
        return LikelihoodOutput(
            output="",
            token_usage=token_usage,
            log_probability_sum=-2.0 * count,
            scored_tokens=count,
            input_tokens=count,
            context_tokens=1,
            truncated_context_tokens=0,
            is_greedy=False,
        )


class PerplexityExperimentChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
        )
        self.config.top_level_path = self.root
        self.source = self.config.experiments.perplexity
        assert self.source.execution is not None
        self.job = self.source.execution
        self.job.window_tokens = 4
        self.path = self.root / self.job.output_file
        self.save_dataset([{"body": "alpha"}, {"body": ""}, {"body": "beta"}])
        self.source.text_column = "body"
        self.tokenizer = MagicMock()
        self.tokenizer.encode.return_value = list(range(10))
        model = MagicMock()
        model.training = False
        self.bundle = ModelBundle(
            model, self.tokenizer, self.root, self.root, "cpu", "float16"
        )
        self.datasets = PipelineRunner(
            self.config, ModelDownloader(), DatasetDownloader()
        )

    def save_dataset(self, rows: list[dict[str, object]]) -> None:
        DatasetDict({"test": Dataset.from_list(rows)}).save_to_disk(
            str(self.root / "datasets/wikitext2")
        )

    def run_pipeline(
        self, scoring: WindowScoringFixture, observer: ObserverFixture | None = None
    ) -> None:
        fixture = observer or ObserverFixture()
        PerplexityPipelineRunner(
            self.config, self.datasets, scoring, fixture.observer
        ).run(self.bundle)

    def rows(self) -> list[dict[str, str]]:
        with self.path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_one_window_then_only_second_and_complete_skips_model(self) -> None:
        scoring = WindowScoringFixture(self.path)
        self.run_pipeline(scoring)
        before = self.path.read_bytes()
        self.assertEqual(len(scoring.calls), 1)
        self.assertEqual(scoring.calls[0].context_tokens, [0])
        self.assertEqual(scoring.calls[0].continuation_tokens, [1, 2, 3])
        self.tokenizer.encode.assert_called_with(
            "alpha\n\n\n\nbeta", add_special_tokens=False
        )
        self.run_pipeline(scoring)
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual(
            [r["call_id"] for r in self.rows()], ["tokens:0:4", "tokens:4:8"]
        )
        self.assertEqual(scoring.calls[1].continuation_tokens, [5, 6, 7])
        self.assertTrue(
            all(r["start_timestamp"] and r["end_timestamp"] for r in self.rows())
        )
        with (
            patch(
                "src.pipeline_runner.ModelLoadingPipelineRunner.paths",
                return_value=(self.root, self.root),
            ),
            patch(
                "src.pipeline_runner.HuggingFaceModelLoader.load_tokenizer",
                return_value=self.tokenizer,
            ),
            patch(
                "src.pipeline_runner.HuggingFaceModelLoader.load",
                side_effect=AssertionError("must not load weights"),
            ),
        ):
            PerplexityPipelineRunner(
                self.config, self.datasets, scoring, ObserverFixture().observer
            ).run()
        self.assertEqual(len(scoring.calls), 2)

    def test_interrupted_call_preserves_previous_and_retries_only_missing(self) -> None:
        self.job.record_limit = None
        scoring = WindowScoringFixture(self.path, fail_on=2)
        observer = ObserverFixture()
        with self.assertRaisesRegex(RuntimeError, "synthetic window failure"):
            self.run_pipeline(scoring, observer)
        self.assertIsNone(observer.observer.started)
        self.assertEqual(len(self.rows()), 1)
        before = self.path.read_bytes()
        resumed = WindowScoringFixture(self.path)
        resumed.expected_saved = 1
        self.run_pipeline(resumed)
        self.assertEqual(len(resumed.calls), 1)
        self.assertEqual(resumed.calls[0].context_tokens, [4])
        self.assertTrue(self.path.read_bytes().startswith(before))

    def test_omitted_limit_include_tail_and_benchmark_handoff(self) -> None:
        fields = self.job.model_dump()
        fields.pop("record_limit")
        fields["remainder"] = "include"
        self.source.execution = PerplexityExecutionConfig(**fields)
        scoring = WindowScoringFixture(self.path)
        self.run_pipeline(scoring)
        self.assertEqual(
            [r["target_token_count"] for r in self.rows()], ["3", "3", "1"]
        )
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(path),
                "--modules",
                "perplexity",
            ],
            check=True,
            capture_output=True,
        )
        with (self.root / "benchmarks/perplexity.csv").open(newline="") as stream:
            summary = list(csv.DictReader(stream))[0]
        self.assertEqual(summary["windows"], "3")
        self.assertEqual(summary["scored_tokens"], "7")
        self.assertAlmostEqual(float(summary["perplexity"]), math.exp(2))
        with self.assertRaises(ValidationError):
            PerplexityExecutionConfig(**{**fields, "record_limit": 0})

    def test_configured_columns_and_saved_settings_are_enforced(self) -> None:
        self.job.output_columns.negative_log_likelihood_sum = "my_loss"
        self.run_pipeline(WindowScoringFixture(self.path))
        self.assertEqual(self.rows()[0]["my_loss"], "6.0")
        self.job.text_separator = " "
        scoring = WindowScoringFixture(self.path)
        with self.assertRaisesRegex(ValueError, "settings or dataset differ"):
            self.run_pipeline(scoring)
        self.assertEqual(scoring.calls, [])
        self.job.text_separator = "\n\n"
        self.job.skip_completed_calls = False
        with self.assertRaises(FileExistsError):
            self.run_pipeline(scoring)

    def test_yaml_selects_only_one_stage_and_cli_overrides(self) -> None:
        self.run_pipeline(WindowScoringFixture(self.path))
        self.config.run.modules = ["perplexity"]
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        # No --modules flag: only the YAML-selected data-only calculator executes.
        subprocess.run(
            [sys.executable, "-m", "src.pipeline_runner", "--config", str(path)],
            check=True,
            capture_output=True,
        )
        self.assertTrue((self.root / "benchmarks/perplexity.csv").exists())
        self.config.run.modules = [
            "experiment_accuracy"
        ]  # Would require missing ARC inputs.
        path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(path),
                "--modules",
                "perplexity",
            ],
            check=True,
            capture_output=True,
        )

    def test_invalid_source_window_and_singleton_tail(self) -> None:
        self.source.text_column = "missing"
        scoring = WindowScoringFixture(self.path)
        with self.assertRaisesRegex(ValueError, "Missing configured column"):
            self.run_pipeline(scoring)
        self.assertFalse(self.path.exists())
        self.source.text_column = "body"
        self.job.window_tokens = 1
        with self.assertRaisesRegex(ValueError, "at least two"):
            self.run_pipeline(scoring)
        self.job.window_tokens = 4
        self.job.scoring.max_input_tokens = 2
        with self.assertRaisesRegex(ValueError, "cap is smaller"):
            self.run_pipeline(scoring)
        self.job.scoring.max_input_tokens = 4
        self.job.remainder = "include"
        identity = RunIdentity(
            model="fixture",
            variant="fp16",
            dataset="wikitext2",
            split="test",
            protocol_id="fixture",
        )
        windows = list(
            PerplexityEntryBuilder.windows(
                list(range(9)), identity, self.job, "fixture"
            )
        )
        self.assertEqual(len(windows), 2)  # Singleton tail has no next-token target.
