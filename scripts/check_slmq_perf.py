import csv
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.benchmarks.slmq_perf import (
    PerformanceBenchmark,
    PerformanceBenchmarkConfig,
    PerformanceInput,
    PerformanceInputColumns,
    PerformancePerplexityRecord,
    PerformancePerplexitySource,
    PerformanceRecord,
    PerformanceResult,
)
from src.factories.benchmarks import benchmark_menu
from src.pipeline_runner import PipelineRunner
from src.utils import ColumnUtils


class PerformanceChecks(unittest.TestCase):
    @staticmethod
    def repository() -> Path:
        return Path(__file__).resolve().parents[1]

    def config(self) -> PerformanceBenchmarkConfig:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        assert config.benchmarks.slmq_perf is not None
        job = config.benchmarks.slmq_perf
        # Synthetic two-task subset; the main YAML lists all five accuracy tasks.
        job.perplexity = None
        job.params.datasets = {"arc_easy": "test", "piqa": "validation"}
        return job

    def perplexity_source(self) -> PerformancePerplexitySource:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        assert config.benchmarks.slmq_perf is not None
        source = config.benchmarks.slmq_perf.perplexity
        assert source is not None
        return source

    def perplexity_records(self) -> list[PerformancePerplexityRecord]:
        columns: dict[str, str] = self.perplexity_source().columns.model_dump()
        with (self.repository() / "tests/fixtures/slmq_perf_perplexity.csv").open(
            newline=""
        ) as stream:
            return [
                PerformancePerplexityRecord.model_validate(
                    ColumnUtils.map_row(row, columns)
                )
                for row in csv.DictReader(stream)
            ]

    def records(self) -> list[PerformanceRecord]:
        columns: dict[str, str] = self.config().columns.model_dump()
        with (self.repository() / "tests/fixtures/slmq_perf.csv").open(
            newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            ColumnUtils.validate_headers(reader.fieldnames, columns.values())
            return [
                PerformanceRecord.model_validate(ColumnUtils.map_row(row, columns))
                for row in reader
            ]

    def test_factory_formula_and_scaling_are_explicit(self) -> None:
        rows = list(
            benchmark_menu["slmq_perf"].run(
                PerformanceInput(
                    perplexity_records=[], config=self.config(), records=self.records()
                )
            )
        )
        self.assertEqual(len(rows), 1)
        result = PerformanceResult(**rows[0])
        # Equal task weighting despite 100 vs 200 questions. Ratios are 0.5 and 1.
        assert result.score is not None
        self.assertAlmostEqual(result.score, math.sqrt(0.625))
        assert result.scaled_score is not None
        self.assertAlmostEqual(result.scaled_score, 100 * math.sqrt(0.625))
        self.assertEqual(result.mean_retention, 0.75)
        self.assertTrue(result.complete_suite)
        config = self.config()
        config.params.dataset_aggregation = "arithmetic_mean"
        config.params.score_scale = 1
        config.params.baseline_variant = "full_precision"
        records = self.records()
        for row in records:
            if row.variant == "fp16":
                row.variant = "full_precision"
        result = PerformanceBenchmark().calculate(
            PerformanceInput(perplexity_records=[], config=config, records=records)
        )[0]
        self.assertEqual(result.score, 0.75)
        self.assertEqual(result.scaled_score, 0.75)
        assert result.rms_retention is not None
        self.assertAlmostEqual(result.rms_retention, math.sqrt(0.625))
        for row in records:
            if row.variant != "full_precision":
                row.accuracy = 1
        result = PerformanceBenchmark().calculate(
            PerformanceInput(perplexity_records=[], config=config, records=records)
        )[0]
        assert result.score is not None
        self.assertGreater(result.score, 1)  # Improvements are not clipped.

    def test_optional_perplexity_uses_inverse_ratio(self) -> None:
        config = self.config()
        config.perplexity = self.perplexity_source()
        result = PerformanceBenchmark().calculate(
            PerformanceInput(
                config=config,
                records=self.records(),
                perplexity_records=self.perplexity_records(),
            )
        )[0]
        # Accuracy ratios 0.5, 1 plus inverse PPL 10/20, all equally weighted.
        assert result.score is not None
        self.assertAlmostEqual(result.score, math.sqrt(0.5))
        self.assertEqual(result.dataset_count, 3)
        self.assertEqual(result.expected_dataset_count, 3)
        self.assertTrue(result.includes_perplexity)
        self.assertEqual(result.perplexity_aggregation, "token_weighted")
        self.assertEqual(result.perplexity_log_base, "e")
        config.perplexity.ratio_direction = "variant_over_baseline"
        direct = PerformanceBenchmark().calculate(
            PerformanceInput(
                config=config,
                records=self.records(),
                perplexity_records=self.perplexity_records(),
            )
        )[0]
        assert direct.score is not None
        self.assertAlmostEqual(direct.score, math.sqrt(1.75))
        self.assertEqual(direct.perplexity_ratio_direction, "variant_over_baseline")

    def test_perplexity_pairs_and_settings_are_validated(self) -> None:
        config = self.config()
        config.perplexity = self.perplexity_source()
        records = self.perplexity_records()
        for invalid in [[], records[:1], records[1:], records + records[:1]]:
            with self.assertRaises(ValueError):
                PerformanceBenchmark().calculate(
                    PerformanceInput(
                        config=config,
                        records=self.records(),
                        perplexity_records=invalid,
                    )
                )
        updates: list[dict[str, object]] = [
            {"scored_tokens": 7},
            {"windows": 1},
            {"log_base": "2"},
            {"aggregation": "mean_window"},
            {"protocol_id": "other"},
            {"dataset": "other"},
            {"split": "train"},
        ]
        for update in updates:
            changed = [
                records[0],
                PerformancePerplexityRecord.model_validate(
                    {**records[1].model_dump(), **update}
                ),
            ]
            with self.subTest(update=update), self.assertRaises(ValueError):
                PerformanceBenchmark().calculate(
                    PerformanceInput(
                        config=config,
                        records=self.records(),
                        perplexity_records=changed,
                    )
                )
        with self.assertRaises(ValidationError):
            PerformancePerplexityRecord.model_validate(
                {**records[0].model_dump(), "perplexity": 0}
            )

    def test_displayed_paper_row_supports_six_metric_interpretation(self) -> None:
        # Table 1 values; question counts below are placeholders for this arithmetic
        # check, not recovered evaluation records or a model reproduction.
        config = self.config()
        values = {
            "mmlu": (31.15, 31.14),
            "arc_challenge": (29.78, 29.69),
            "arc_easy": (58.84, 58.54),
            "piqa": (69.60, 68.55),
            "hellaswag": (42.14, 42.03),
        }
        config.params.datasets = {
            name: ("validation" if name in {"piqa", "hellaswag"} else "test")
            for name in values
        }
        records = [
            PerformanceRecord.model_validate(
                {
                    **self.records()[0].model_dump(),
                    "dataset": dataset,
                    "split": config.params.datasets[dataset],
                    "variant": variant,
                    "accuracy": accuracy / 100,
                }
            )
            for dataset, pair in values.items()
            for variant, accuracy in zip(
                ["fp16", "smoothquant_w8a8"], pair, strict=True
            )
        ]
        config.perplexity = self.perplexity_source()
        perplexities = [
            PerformancePerplexityRecord.model_validate(
                {**row.model_dump(), "perplexity": value}
            )
            for row, value in zip(
                self.perplexity_records(), [15.44, 15.67], strict=True
            )
        ]
        six = PerformanceBenchmark().calculate(
            PerformanceInput(
                config=config, records=records, perplexity_records=perplexities
            )
        )[0]
        self.assertEqual(six.dataset_count, 6)
        assert six.scaled_score is not None
        self.assertAlmostEqual(six.scaled_score, 99.32, places=2)
        config.perplexity = None
        five = PerformanceBenchmark().calculate(
            PerformanceInput(config=config, records=records, perplexity_records=[])
        )[0]
        assert five.scaled_score is not None
        self.assertAlmostEqual(five.scaled_score, 99.48, places=2)
        assert five.scaled_score is not None
        assert six.scaled_score is not None
        self.assertNotAlmostEqual(five.scaled_score, six.scaled_score, places=2)

    def test_zero_baseline_can_be_recorded_without_inventing_a_score(self) -> None:
        config = self.config()
        config.params.zero_baseline = "record_null"
        records = self.records()
        for row in records:
            if row.variant == "fp16":
                row.accuracy = 0
        result = PerformanceBenchmark().calculate(
            PerformanceInput(
                perplexity_records=[],
                config=config,
                records=records,
            )
        )[0]
        self.assertEqual(result.score_status, "undefined_zero_baseline")
        self.assertIsNone(result.score)
        self.assertIsNone(result.scaled_score)
        self.assertIsNone(result.mean_retention)
        self.assertEqual(
            set((result.undefined_datasets or "").split(";")), {"arc_easy", "piqa"}
        )
        self.assertEqual(result.dataset_count, 2)
        self.assertTrue(result.complete_suite)

    def test_baselines_must_match_and_be_nonzero(self) -> None:
        original = self.records()
        cases = [
            [row for row in original if row.variant != "fp16"],
            [
                PerformanceRecord.model_validate(
                    {
                        **row.model_dump(),
                        "protocol_id": "other_protocol"
                        if row.variant == "fp16"
                        else row.protocol_id,
                    }
                )
                for row in original
            ],
            [
                PerformanceRecord.model_validate(
                    {
                        **row.model_dump(),
                        "questions": row.questions + 1
                        if row.variant == "fp16"
                        else row.questions,
                    }
                )
                for row in original
            ],
            [
                PerformanceRecord.model_validate(
                    {
                        **row.model_dump(),
                        "accuracy": 0 if row.variant == "fp16" else row.accuracy,
                    }
                )
                for row in original
            ],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(ValueError):
                PerformanceBenchmark().calculate(
                    PerformanceInput(
                        perplexity_records=[], config=self.config(), records=records
                    )
                )

    def test_dataset_selection_and_partial_suite_policy(self) -> None:
        config = self.config()
        records = self.records()[:-1]
        with self.assertRaisesRegex(ValueError, "Incomplete dataset suite"):
            PerformanceBenchmark().calculate(
                PerformanceInput(perplexity_records=[], config=config, records=records)
            )
        config.params.require_complete_suite = False
        result = PerformanceBenchmark().calculate(
            PerformanceInput(perplexity_records=[], config=config, records=records)
        )[0]
        self.assertFalse(result.complete_suite)
        self.assertEqual((result.dataset_count, result.expected_dataset_count), (1, 2))
        self.assertEqual(result.score, 0.5)
        with self.assertRaisesRegex(ValueError, "Missing baseline dataset"):
            PerformanceBenchmark().calculate(
                PerformanceInput(
                    perplexity_records=[], config=config, records=self.records()[1:]
                )
            )
        config.params.datasets = {"arc_easy": "test"}
        with self.assertRaisesRegex(ValueError, "Unconfigured accuracy dataset"):
            PerformanceBenchmark().calculate(
                PerformanceInput(
                    perplexity_records=[], config=config, records=self.records()
                )
            )
        config.params.datasets = {"arc_easy": "validation", "piqa": "validation"}
        with self.assertRaisesRegex(ValueError, "Unexpected split"):
            PerformanceBenchmark().calculate(
                PerformanceInput(
                    perplexity_records=[], config=config, records=self.records()
                )
            )

    def test_duplicates_empty_baseline_only_and_invalid_values_raise(self) -> None:
        records = self.records()
        for invalid in [[], records + records[:1], records[:2]]:
            with self.assertRaises(ValueError):
                PerformanceBenchmark().calculate(
                    PerformanceInput(
                        perplexity_records=[], config=self.config(), records=invalid
                    )
                )
        updates: list[dict[str, object]] = [
            {"accuracy": -0.1},
            {"accuracy": 1.1},
            {"accuracy": float("nan")},
            {"accuracy": float("inf")},
            {"questions": 0},
            {"scoring_rule": ""},
        ]
        for update in updates:
            with self.subTest(update=update), self.assertRaises(ValidationError):
                PerformanceRecord.model_validate({**records[0].model_dump(), **update})
        with self.assertRaises(ValidationError):
            PerformanceBenchmarkConfig.model_validate(
                {
                    **self.config().model_dump(),
                    "params": {**self.config().params.model_dump(), "datasets": {}},
                }
            )

    def test_models_protocols_and_scoring_settings_are_separate(self) -> None:
        records = self.records()
        for update in [
            {"model": "bigger_model"},
            {"protocol_id": "another_suite"},
            {"scoring_rule": "per_character"},
            {"accuracy_aggregation": "macro"},
        ]:
            records.extend(
                PerformanceRecord.model_validate({**row.model_dump(), **update})
                for row in self.records()
            )
        forward = PerformanceBenchmark().calculate(
            PerformanceInput(
                perplexity_records=[], config=self.config(), records=records
            )
        )
        reverse = PerformanceBenchmark().calculate(
            PerformanceInput(
                perplexity_records=[],
                config=self.config(),
                records=list(reversed(records)),
            )
        )
        self.assertEqual(len(forward), 5)
        self.assertEqual(
            sorted(row.scaled_score for row in forward),
            sorted(row.scaled_score for row in reverse),
        )
        self.assertEqual({row.model for row in forward}, {"smollm135m", "bigger_model"})

    def test_cli_reads_previous_stage_files_and_mapped_headers(self) -> None:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import src.pipeline_runner; assert not {'torch', 'transformers', 'datasets', 'huggingface_hub'}.intersection(sys.modules)",
            ],
            check=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "benchmarks").mkdir()
            (root / "results").mkdir()
            config = PipelineRunner.read_config(
                self.repository() / "configs/acquisition.yaml"
            )
            config.top_level_path = root
            assert config.benchmarks is not None
            stage = config.benchmarks
            accuracy = stage.accuracy
            perplexity = stage.perplexity
            stage.accuracy = None
            stage.perplexity = None
            stage.inference = None
            stage.quantization_cost = None
            job = self.config()
            stage.slmq_perf = job
            columns: dict[str, str] = job.columns.model_dump()
            renamed = {column: f"saved_{column}" for column in columns.values()}
            with (self.repository() / "tests/fixtures/slmq_perf.csv").open(
                newline=""
            ) as stream:
                source_rows = list(csv.DictReader(stream))
            with (root / "benchmarks/renamed.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=list(reversed(renamed.values()))
                )
                writer.writeheader()
                writer.writerows(
                    {renamed[key]: value for key, value in row.items()}
                    for row in source_rows
                )
            job.columns = PerformanceInputColumns(
                **{role: renamed[column] for role, column in columns.items()}
            )
            job.input_files = [Path("../benchmarks/renamed.csv")]
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            command = [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(path),
                "--modules",
                "slmq_perf",
            ]
            environment = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            subprocess.run(command, check=True, env=environment, capture_output=True)
            output = root / "benchmarks/slmq_perf.csv"
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertAlmostEqual(
                float(rows[0]["scaled_score"]), 100 * math.sqrt(0.625)
            )
            before = output.read_bytes()
            repeated = subprocess.run(
                command, check=True, env=environment, capture_output=True, text=True
            )
            self.assertIn("skipping", repeated.stderr)
            self.assertEqual(before, output.read_bytes())
            # Actual production accuracy stage writes its CSV before composite reads it.
            stage.accuracy = accuracy
            shutil.copyfile(
                self.repository() / "tests/fixtures/accuracy.csv",
                root / "results/accuracy.csv",
            )
            job.columns = self.config().columns
            job.input_files = self.config().input_files
            job.output_file = Path("chain.csv")
            job.params.datasets = {"arc_easy": "test"}
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(
                command + ["accuracy"], check=True, env=environment, capture_output=True
            )
            with (root / "benchmarks/chain.csv").open(newline="") as stream:
                chain = list(csv.DictReader(stream))
            self.assertEqual(
                len(chain), 2
            )  # Raw and character-normalized stay separate.
            self.assertEqual([float(row["scaled_score"]) for row in chain], [50, 50])
            stage.accuracy = None
            job.output_file = Path("replayed.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(command, check=True, env=environment, capture_output=True)
            with (root / "benchmarks/replayed.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), chain)
            # Reuse saved accuracy, run the production PPL stage, then read both
            # persisted summaries. Align the fixture's suite-level protocol ID.
            with (self.repository() / "tests/fixtures/perplexity.csv").open(
                newline=""
            ) as stream:
                raw_ppl = list(csv.DictReader(stream))
            with (root / "results/perplexity.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(raw_ppl[0]))
                writer.writeheader()
                writer.writerows(
                    {**row, "protocol_id": "synthetic_choice_v1"} for row in raw_ppl
                )
            stage.perplexity = perplexity
            job.perplexity = self.perplexity_source()
            job.output_file = Path("with_perplexity.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(
                command + ["perplexity"],
                check=True,
                env=environment,
                capture_output=True,
            )
            with (root / "benchmarks/with_perplexity.csv").open(newline="") as stream:
                combined = list(csv.DictReader(stream))
            self.assertEqual(len(combined), 2)
            self.assertAlmostEqual(
                float(combined[0]["score"]), math.sqrt((0.5**2 + math.exp(-1) ** 2) / 2)
            )
            job.columns.accuracy = "missing_accuracy"
            job.output_file = Path("invalid.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            failed = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Missing configured CSV columns", failed.stderr)
            self.assertFalse((root / "benchmarks/invalid.csv").exists())


if __name__ == "__main__":
    unittest.main()
