import csv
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
    AccuracyInputColumns,
    AccuracyParameters,
    AccuracyRecord,
    AccuracyResult,
)
from src.factories.benchmarks import benchmark_menu
from src.models.config import BenchmarkConfig
from src.pipeline_runner import PipelineRunner
from src.utils import ColumnUtils


class AccuracyChecks(unittest.TestCase):
    @staticmethod
    def fixture() -> Path:
        return Path(__file__).resolve().parents[1] / "tests/fixtures/accuracy.csv"

    def records(self) -> list[AccuracyRecord]:
        columns: dict[str, str] = self.config().columns.model_dump()
        with self.fixture().open(newline="") as stream:
            reader = csv.DictReader(stream)
            ColumnUtils.validate_headers(reader.fieldnames, columns.values())
            return [
                AccuracyRecord.model_validate(ColumnUtils.map_row(row, columns))
                for row in reader
            ]

    @staticmethod
    def config() -> AccuracyBenchmarkConfig:
        return AccuracyBenchmarkConfig(
            input_files=[Path("accuracy.csv")],
            output_file=Path("accuracy.csv"),
            columns=AccuracyInputColumns(
                model="model",
                variant="variant",
                dataset="dataset",
                split="split",
                protocol_id="protocol_id",
                call_id="call_id",
                entry_id="entry_id",
                category="category",
                choice_index="choice_index",
                choice_count="choice_count",
                reference_choice="reference_choice",
                log_probability_sum="choice_logprob",
                scored_tokens="continuation_token_count",
                choice_characters="choice_character_count",
            ),
            params=AccuracyParameters(
                scoring_rules=["sum", "per_token", "per_character"],
                tie_break="first",
                aggregation="micro",
                score_scale=100,
                baseline_variant="fp16",
            ),
        )

    def test_zero_reference_retention_can_be_saved_as_explicitly_undefined(
        self,
    ) -> None:
        config = self.config()
        config.params.scoring_rules = ["sum"]
        config.params.zero_baseline = "record_null"
        records = self.records()
        for row in records:
            row.reference_choice = (row.reference_choice + 1) % row.choice_count
        rows = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        for result in rows:
            self.assertIsNone(result.accuracy_retention)
            self.assertEqual(
                result.retention_status,
                "reference" if result.variant == "fp16" else "undefined_zero_baseline",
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
        characters = results[("smoothquant_w8a8", "per_character")]
        self.assertEqual(characters.scaled_accuracy, 50)
        self.assertEqual(characters.scaled_accuracy_retention, 50)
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
            {"choice_characters": 0},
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
        config = self.config()
        config.params.baseline_variant = None
        config.params.scoring_rules = ["sum"]
        micro = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        config.params.aggregation = "macro"
        macro = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        self.assertAlmostEqual(micro[0].accuracy, 2 / 3)
        self.assertEqual(macro[0].accuracy, 0.75)

    def test_tie_policy_is_configurable(self) -> None:
        records = self.records()[:2]
        for record in records:
            record.log_probability_sum = -1
        config = self.config()
        config.params.baseline_variant = None
        config.params.scoring_rules = ["sum"]
        first = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        self.assertEqual(first[0].accuracy, 1)
        config.params.tie_break = "last"
        last = AccuracyBenchmark().calculate(
            AccuracyInput(config=config, records=records)
        )
        self.assertEqual(last[0].accuracy, 0)
        config.params.tie_break = "error"
        with self.assertRaisesRegex(ValueError, "Tied"):
            AccuracyBenchmark().calculate(AccuracyInput(config=config, records=records))

    def test_zero_baseline_retention_is_rejected(self) -> None:
        records = self.records()
        for record in records:
            if record.variant == "fp16":
                record.log_probability_sum = (
                    -5 if record.choice_index == record.reference_choice else -1
                )
        config = self.config()
        config.params.scoring_rules = ["sum"]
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
            shutil.copyfile(self.fixture(), root / "results/accuracy.csv")
            config_path = root / "config.yaml"
            stage = BenchmarkConfig(
                input_path=Path("results"),
                output_path=Path("benchmarks"),
                skip_existing_outputs=True,
                accuracy=self.config(),
                perplexity=None,
                inference=None,
                quantization_cost=None,
                slmq_perf=None,
                slmq_infer=None,
                slmq_quant=None,
            )
            assert stage.accuracy is not None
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
            self.assertEqual(len(rows), 6)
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

            # Rename EVERY source header and reverse the physical column order.
            # YAML declares the mapping; neither names nor indices are assumed.
            with (root / "results/accuracy.csv").open(newline="") as stream:
                source_rows = list(csv.DictReader(stream))
            mapping: dict[str, str] = stage.accuracy.columns.model_dump()
            renamed = {name: f"producer_{name}" for name in source_rows[0]}
            with (root / "results/renamed.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=list(reversed(renamed.values()))
                )
                writer.writeheader()
                writer.writerows(
                    {renamed[name]: value for name, value in row.items()}
                    for row in source_rows
                )
            stage.accuracy.input_files = [Path("renamed.csv")]
            stage.accuracy.output_file = Path("renamed_report.csv")
            stage.accuracy.columns = AccuracyInputColumns(
                **{role: renamed[column] for role, column in mapping.items()}
            )
            config_path.write_text(
                yaml.safe_dump(pipeline_config.model_dump(mode="json"))
            )
            subprocess.run(command, check=True, env=environment, capture_output=True)
            with (root / "benchmarks/renamed_report.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), rows)

            stage.accuracy.columns.log_probability_sum = "missing_score"
            stage.accuracy.output_file = Path("missing_report.csv")
            config_path.write_text(
                yaml.safe_dump(pipeline_config.model_dump(mode="json"))
            )
            missing = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Missing configured CSV columns", missing.stderr)
            self.assertIn("missing_score", missing.stderr)
            self.assertFalse((root / "benchmarks/missing_report.csv").exists())

            stage.accuracy.output_file = Path("invalid_report.txt")
            config_path.write_text(
                yaml.safe_dump(pipeline_config.model_dump(mode="json"))
            )
            invalid_format = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(invalid_format.returncode, 0)
            self.assertIn("output_file must end in .csv", invalid_format.stderr)

    def test_header_validation_rejects_missing_or_duplicate_headers(self) -> None:
        with self.assertRaisesRegex(ValueError, "header is required"):
            ColumnUtils.validate_headers(None, ["score"])
        with self.assertRaisesRegex(ValueError, "Duplicate CSV headers"):
            ColumnUtils.validate_headers(["score", "score"], ["score"])
        with self.assertRaisesRegex(ValueError, "Missing configured CSV columns"):
            ColumnUtils.validate_headers(["other"], ["score"])


if __name__ == "__main__":
    unittest.main()
