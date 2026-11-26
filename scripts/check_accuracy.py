import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.benchmarks.accuracy import (
    AccuracyBenchmark,
    AccuracyBenchmarkConfig,
    AccuracyInput,
    AccuracyRecord,
    AccuracyResult,
)
from src.factories.benchmarks import benchmark_menu
from src.models.config import BenchmarkConfig
from src.pipeline_runner import PipelineRunner


class AccuracyChecks(unittest.TestCase):
    @staticmethod
    def fixture() -> Path:
        return Path(__file__).resolve().parents[1] / "tests/fixtures/accuracy.jsonl"

    def records(self) -> list[AccuracyRecord]:
        return [
            AccuracyRecord.model_validate_json(line)
            for line in self.fixture().read_text().splitlines()
        ]

    @staticmethod
    def config() -> AccuracyBenchmarkConfig:
        return AccuracyBenchmarkConfig(
            input_files=[Path("accuracy.jsonl")],
            output_file=Path("accuracy.csv"),
            scoring_rules=["sum", "per_token"],
            tie_break="first",
            aggregation="micro",
            score_scale=100,
            baseline_variant="fp16",
        )

    def test_production_factory_scores_and_retention(self) -> None:
        rows = list(
            benchmark_menu["accuracy"].run(
                AccuracyInput(config=self.config(), records=self.records())
            )
        )
        results = {
            (result.variant, result.scoring_rule): result
            for result in [AccuracyResult(**row) for row in rows]
        }
        self.assertEqual(results[("fp16", "sum")].accuracy, 1)
        raw = results[("smoothquant_w8a8", "sum")]
        normalized = results[("smoothquant_w8a8", "per_token")]
        self.assertEqual(raw.questions, 2)
        self.assertEqual(raw.correct, 1)
        self.assertEqual(raw.scaled_accuracy, 50)
        self.assertEqual(raw.accuracy_retention, 0.5)
        self.assertEqual(normalized.scaled_accuracy, 100)
        self.assertEqual(normalized.scaled_accuracy_retention, 100)
        self.assertIsNone(results[("fp16", "sum")].accuracy_retention)

    def test_incomplete_and_duplicate_calls_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            AccuracyBenchmark().calculate(
                AccuracyInput(config=self.config(), records=self.records()[:-1])
            )
        with self.assertRaisesRegex(ValueError, "Duplicate call"):
            AccuracyBenchmark().calculate(
                AccuracyInput(
                    config=self.config(), records=self.records() + self.records()[:1]
                )
            )

    def test_different_question_sets_cannot_be_compared(self) -> None:
        records = [
            record
            for record in self.records()
            if record.variant == "fp16" or record.entry_id != "q2"
        ]
        with self.assertRaisesRegex(ValueError, "question sets must match"):
            AccuracyBenchmark().calculate(
                AccuracyInput(config=self.config(), records=records)
            )

    def test_malformed_scores_and_lengths_are_rejected(self) -> None:
        row = self.records()[0].model_dump()
        updates: list[dict[str, object]] = [
            {"scored_tokens": 0},
            {"log_probability_sum": float("nan")},
        ]
        for update in updates:
            with self.assertRaises(ValidationError):
                AccuracyRecord.model_validate({**row, **update})

    def test_micro_and_macro_aggregation(self) -> None:
        records = [record for record in self.records() if record.variant == "fp16"]
        for record in records:
            record.category = "category_a"
            if record.entry_id == "q2":
                record.log_probability_sum = -1 if record.choice_index == 0 else -4
        for record in records[:2]:
            records.append(
                AccuracyRecord.model_validate(
                    {
                        **record.model_dump(),
                        "entry_id": "q3",
                        "call_id": f"q3:{record.choice_index}",
                        "category": "category_b",
                    }
                )
            )
        config = self.config().model_copy(
            update={"baseline_variant": None, "scoring_rules": ["sum"]}
        )
        micro = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        config.aggregation = "macro"
        macro = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        self.assertAlmostEqual(micro[0].accuracy, 2 / 3)
        self.assertEqual(macro[0].accuracy, 0.75)

    def test_tie_policy_is_configurable(self) -> None:
        records = self.records()[:2]
        for record in records:
            record.log_probability_sum = -1
        config = self.config().model_copy(
            update={"baseline_variant": None, "scoring_rules": ["sum"]}
        )
        first = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        self.assertEqual(first[0].accuracy, 1)
        config.tie_break = "last"
        last = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        self.assertEqual(last[0].accuracy, 0)
        config.tie_break = "error"
        with self.assertRaisesRegex(ValueError, "Tied"):
            AccuracyBenchmark().calculate(AccuracyInput(config=config, records=records))

    def test_zero_baseline_retention_is_rejected(self) -> None:
        records = self.records()
        for record in records:
            if record.variant == "fp16":
                record.log_probability_sum = (
                    -5 if record.choice_index == record.reference_choice else -1
                )
        config = self.config().model_copy(update={"scoring_rules": ["sum"]})
        with self.assertRaisesRegex(ValueError, "zero baseline"):
            AccuracyBenchmark().calculate(AccuracyInput(config=config, records=records))

    def test_cli_uses_same_data_contract_without_llm_dependencies(self) -> None:
        # A fresh process proves benchmark entry points do not import model SDKs.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import src.pipeline_runner; "
                "assert not {'torch','transformers','datasets','huggingface_hub'} "
                ".intersection(sys.modules)",
            ],
            check=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "results").mkdir()
            shutil.copyfile(self.fixture(), root / "results/accuracy.jsonl")
            config_path = root / "config.yaml"
            stage = BenchmarkConfig(
                input_path=Path("results"),
                output_path=Path("benchmarks"),
                skip_existing_outputs=True,
                accuracy=self.config(),
            )
            pipeline_config = PipelineRunner.read_config(
                Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
            )
            pipeline_config.top_level_path = root
            pipeline_config.benchmarks = stage
            config_path.write_text(
                yaml.safe_dump(pipeline_config.model_dump(mode="json"))
            )
            command = [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(config_path),
                "--modules",
                "accuracy",
            ]
            environment = os.environ.copy()
            environment["HF_HUB_OFFLINE"] = "1"
            environment["HF_DATASETS_OFFLINE"] = "1"
            subprocess.run(command, check=True, env=environment, capture_output=True)
            output = root / "benchmarks/accuracy.csv"
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            before = output.read_bytes()
            repeated = subprocess.run(
                command, check=True, env=environment, capture_output=True, text=True
            )
            self.assertIn("skipping", repeated.stderr)
            self.assertEqual(before, output.read_bytes())
            stage.skip_existing_outputs = False
            config_path.write_text(
                yaml.safe_dump(pipeline_config.model_dump(mode="json"))
            )
            refused = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("FileExistsError", refused.stderr)
            self.assertEqual(before, output.read_bytes())
            stage.skip_existing_outputs = True

            stage.accuracy.output_file = Path("accuracy.jsonl")
            config_path.write_text(
                yaml.safe_dump(pipeline_config.model_dump(mode="json"))
            )
            subprocess.run(command, check=True, env=environment, capture_output=True)
            results = [
                AccuracyResult(**json.loads(line))
                for line in (root / "benchmarks/accuracy.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(len(results), 4)


if __name__ == "__main__":
    unittest.main()
