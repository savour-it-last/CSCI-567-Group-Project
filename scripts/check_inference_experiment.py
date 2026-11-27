import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import yaml
from datasets import Dataset, DatasetDict

from base import BaseModelRunner, TokenUsage
from scripts.check_accuracy_experiment import ObserverFixture
from src.benchmarks.inference import InferenceBenchmark, InferenceInput, InferenceRecord
from src.datasets.dataset_downloader import DatasetDownloader
from src.model_runners.forward import ForwardInput, ForwardOutput
from src.models.base import ModelBundle
from src.models.model_downloader import ModelDownloader
from src.pipeline_runner import InferencePipelineRunner, PipelineRunner


class ForwardFixture(BaseModelRunner):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[ForwardInput] = []
        self.fail_on: int | None = None
        self.saved_count = 0

    def run(
        self, model: Any, input_data: Any, token_usage: TokenUsage
    ) -> ForwardOutput:
        if not isinstance(input_data, ForwardInput):
            raise TypeError("Expected ForwardInput")
        with self.path.open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == self.saved_count
        self.calls.append(input_data)
        if len(self.calls) == self.fail_on:
            raise RuntimeError("synthetic forward failure")
        self.saved_count += 1
        return ForwardOutput(
            output="",
            token_usage=token_usage,
            elapsed_seconds=0.1,
            peak_gpu_memory_bytes=None,
            model_parameters=10,
            macs=200,
            flops=400 if input_data.profile else None,
        )


class InferenceExperimentChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
        )
        self.config.top_level_path = self.root
        source = self.config.experiments.inference
        assert source.execution is not None
        self.job = source.execution
        self.job.sequence_length = 4
        self.job.warmup_iterations = 1
        self.job.measured_iterations = 2
        self.path = self.root / self.job.output_file
        assert (
            self.config.benchmarks is not None
            and self.config.benchmarks.inference is not None
        )
        self.benchmark = self.config.benchmarks.inference
        self.benchmark.params.sequence_length = 4
        self.benchmark.params.warmup_iterations = 1
        self.benchmark.params.measured_iterations = 2
        self.benchmark.params.require_gpu_memory = False
        DatasetDict(
            {"test": Dataset.from_list([{"text": "water stone"}])}
        ).save_to_disk(str(self.root / "datasets/wikitext2"))
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "weights.safetensors").write_bytes(b"syntheticweights")
        tokenizer = MagicMock()
        tokenizer.encode.return_value = list(range(8))
        model = MagicMock()
        model.training = False
        self.bundle = ModelBundle(
            model, tokenizer, checkpoint, checkpoint, "cpu", "float16"
        )
        self.datasets = PipelineRunner(
            self.config, ModelDownloader(), DatasetDownloader()
        )
        self.scoring = ForwardFixture(self.path)

    def run_pipeline(self, observer: ObserverFixture | None = None) -> None:
        fixture = observer or ObserverFixture()
        InferencePipelineRunner(
            self.config, self.datasets, self.scoring, fixture.observer
        ).run(self.bundle)

    def rows(self) -> list[dict[str, str]]:
        with self.path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_resume_rewarms_new_session_without_repeating_profile_or_measured_calls(
        self,
    ) -> None:
        self.run_pipeline()
        first = self.rows()
        self.assertEqual([r["phase"] for r in first], ["profile", "warmup", "measured"])
        before = self.path.read_bytes()
        self.run_pipeline()
        complete = self.rows()
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual([r["phase"] for r in complete[3:]], ["warmup", "measured"])
        self.assertNotEqual(complete[2]["session_id"], complete[4]["session_id"])
        self.assertEqual(
            [r["iteration"] for r in complete if r["phase"] == "measured"], ["0", "1"]
        )
        self.assertEqual(sum(call.profile for call in self.scoring.calls), 1)
        with patch(
            "src.pipeline_runner.HuggingFaceModelLoader.load",
            side_effect=AssertionError("must not load"),
        ):
            InferencePipelineRunner(
                self.config, self.datasets, self.scoring, ObserverFixture().observer
            ).run()
        self.assertEqual(len(self.scoring.calls), 5)
        self.assertTrue(
            all(r["start_timestamp"] and r["end_timestamp"] for r in complete)
        )
        self.assertTrue(all(r["gpu_peak_bytes"] == "" for r in complete))
        path = self.root / "config.yaml"
        self.config.run.modules = ["inference"]
        path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        subprocess.run(
            [sys.executable, "-m", "src.pipeline_runner", "--config", str(path)],
            check=True,
            capture_output=True,
        )
        with (self.root / "benchmarks/inference.csv").open(newline="") as stream:
            summary = list(csv.DictReader(stream))[0]
        self.assertEqual(summary["measured_iterations"], "2")
        self.assertEqual(summary["warmup_iterations"], "2")
        self.assertEqual(summary["complete_run"], "True")
        self.assertEqual(summary["peak_gpu_memory_bytes"], "")

    def test_failure_during_warmup_is_retried_in_a_fresh_session(self) -> None:
        self.scoring.fail_on = 2
        observer = ObserverFixture()
        with self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
            self.run_pipeline(observer)
        self.assertIsNone(observer.observer.started)
        self.assertEqual([r["phase"] for r in self.rows()], ["profile"])
        self.scoring.fail_on = None
        self.run_pipeline()
        self.assertEqual(
            [r["phase"] for r in self.rows()], ["profile", "warmup", "measured"]
        )

    def test_abandoned_partial_warmups_are_kept_but_not_treated_as_measurements(
        self,
    ) -> None:
        self.job.warmup_iterations = self.benchmark.params.warmup_iterations = 2
        self.job.measured_iterations = self.benchmark.params.measured_iterations = 1
        self.scoring.fail_on = 3  # Profile and one warmup saved; second warmup fails.
        with self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
            self.run_pipeline()
        self.scoring.fail_on = None
        self.run_pipeline()
        columns = self.job.output_columns.model_dump(exclude_none=True)
        records = [
            InferenceRecord.model_validate(
                {role: row[column] for role, column in columns.items()}
            )
            for row in self.rows()
        ]
        summary = InferenceBenchmark().calculate(
            InferenceInput(config=self.benchmark, records=records)
        )[0]
        self.assertEqual(summary.warmup_iterations, 3)
        self.assertEqual(summary.expected_warmup_iterations, 2)
        self.assertTrue(summary.complete_run)
        self.assertEqual(summary.measured_iterations, 1)

    def test_shape_mappings_changed_settings_and_artifacts_are_checked(self) -> None:
        self.job.input_token_offset = 6
        with self.assertRaisesRegex(ValueError, "Corpus is too short"):
            self.run_pipeline()
        self.assertFalse(self.path.exists())
        self.job.input_token_offset = 0
        self.job.output_columns.elapsed_seconds = "my_latency"
        self.run_pipeline()
        self.assertIn("my_latency", self.rows()[0])
        self.job.use_cache = True
        with self.assertRaisesRegex(ValueError, "settings or dataset differ"):
            self.run_pipeline()
        self.job.use_cache = False
        (self.bundle.checkpoint_path / "weights.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact size changed"):
            self.run_pipeline()

    def test_gpu_memory_is_required_for_paper_but_not_cpu_diagnostics(self) -> None:
        self.job.record_limit = None
        self.run_pipeline()
        columns = self.job.output_columns.model_dump(exclude_none=True)
        records = [
            InferenceRecord.model_validate(
                {role: row[column] for role, column in columns.items()}
            )
            for row in self.rows()
        ]
        self.benchmark.params.require_gpu_memory = True
        with self.assertRaisesRegex(ValueError, "GPU peak memory is required"):
            InferenceBenchmark().calculate(
                InferenceInput(config=self.benchmark, records=records)
            )
        self.benchmark.params.require_gpu_memory = False
        records[-1].session_id = "unwarmed_session"
        with self.assertRaisesRegex(ValueError, "warmup iterations"):
            InferenceBenchmark().calculate(
                InferenceInput(config=self.benchmark, records=records)
            )
