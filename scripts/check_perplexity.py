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

from src.benchmarks.perplexity import (
    PerplexityBenchmark,
    PerplexityBenchmarkConfig,
    PerplexityInput,
    PerplexityInputColumns,
    PerplexityRecord,
    PerplexityResult,
)
from src.factories.benchmarks import benchmark_menu
from src.pipeline_runner import PipelineRunner
from src.utils import ColumnUtils


class PerplexityChecks(unittest.TestCase):
    @staticmethod
    def repository() -> Path:
        return Path(__file__).resolve().parents[1]

    def config(self) -> PerplexityBenchmarkConfig:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        assert config.benchmarks.perplexity is not None
        return config.benchmarks.perplexity

    def records(self) -> list[PerplexityRecord]:
        columns: dict[str, str] = self.config().columns.model_dump()
        with (self.repository() / "tests/fixtures/perplexity.csv").open(
            newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            ColumnUtils.validate_headers(reader.fieldnames, columns.values())
            return [
                PerplexityRecord.model_validate(ColumnUtils.map_row(row, columns))
                for row in reader
            ]

    def test_factory_uses_token_weighted_corpus_loss(self) -> None:
        rows = list(
            benchmark_menu["perplexity"].run(
                PerplexityInput(config=self.config(), records=self.records())
            )
        )
        results = [PerplexityResult(**row) for row in rows]
        self.assertEqual(len(results), 2)
        baseline, quantized = results
        self.assertEqual((baseline.windows, baseline.scored_tokens), (2, 8))
        self.assertEqual(baseline.negative_log_likelihood_sum, 14)
        self.assertEqual(baseline.mean_negative_log_likelihood, 1.75)
        self.assertAlmostEqual(baseline.perplexity, math.exp(1.75))
        self.assertAlmostEqual(quantized.perplexity, math.exp(2.75))
        # Neither averaging per-window PPL nor unweighted window loss is corpus PPL.
        self.assertNotAlmostEqual(baseline.perplexity, (math.e + math.exp(2)) / 2)
        self.assertNotAlmostEqual(baseline.perplexity, math.exp(1.5))

    def test_explicit_reduction_and_log_units(self) -> None:
        config = self.config()
        config.params.aggregation = "mean_window"
        result = PerplexityBenchmark().calculate(
            PerplexityInput(config=config, records=self.records())
        )
        self.assertAlmostEqual(result[0].perplexity, math.exp(1.5))
        config.params.log_base = "2"
        result = PerplexityBenchmark().calculate(
            PerplexityInput(config=config, records=self.records())
        )
        self.assertAlmostEqual(result[0].perplexity, 2**1.5)
        # Both reductions coincide for the fixed-size windows used upstream.
        records = self.records()[:2]
        records[1].scored_tokens = records[0].scored_tokens
        window = PerplexityBenchmark().calculate(
            PerplexityInput(config=config, records=records)
        )
        config.params.aggregation = "token_weighted"
        corpus = PerplexityBenchmark().calculate(
            PerplexityInput(config=config, records=records)
        )
        self.assertEqual(window[0].perplexity, corpus[0].perplexity)

    def test_duplicate_calls_windows_and_empty_input_raise(self) -> None:
        records = self.records()
        with self.assertRaisesRegex(ValueError, "Duplicate call"):
            PerplexityBenchmark().calculate(
                PerplexityInput(config=self.config(), records=records + records[:1])
            )
        records[1].entry_id = records[0].entry_id
        with self.assertRaisesRegex(ValueError, "Duplicate text window"):
            PerplexityBenchmark().calculate(
                PerplexityInput(config=self.config(), records=records)
            )
        with self.assertRaisesRegex(ValueError, "requires saved"):
            PerplexityBenchmark().calculate(
                PerplexityInput(config=self.config(), records=[])
            )

    def test_invalid_statistics_and_overflow_raise(self) -> None:
        row = self.records()[0].model_dump()
        updates: list[dict[str, object]] = [
            {"scored_tokens": 0},
            {"scored_tokens": 1.5},
            {"negative_log_likelihood_sum": -1},
            {"negative_log_likelihood_sum": float("nan")},
            {"negative_log_likelihood_sum": float("inf")},
        ]
        for update in updates:
            with self.subTest(update=update), self.assertRaises(ValidationError):
                PerplexityRecord.model_validate({**row, **update})
        record = PerplexityRecord.model_validate(
            {**row, "negative_log_likelihood_sum": 10000}
        )
        with self.assertRaises(OverflowError):
            PerplexityBenchmark().calculate(
                PerplexityInput(config=self.config(), records=[record])
            )
        config = self.config().model_dump()
        config["params"] = {"log_base": "10", "aggregation": "token_weighted"}
        with self.assertRaises(ValidationError):
            PerplexityBenchmarkConfig.model_validate(config)

    def test_runs_stay_separate_and_order_independent(self) -> None:
        records = self.records()
        records[1].protocol_id = "different_protocol"
        records[3].model = "bigger_model"
        forward = PerplexityBenchmark().calculate(
            PerplexityInput(config=self.config(), records=records)
        )
        reverse = PerplexityBenchmark().calculate(
            PerplexityInput(config=self.config(), records=list(reversed(records)))
        )
        self.assertEqual(len(forward), 4)
        self.assertEqual(
            {r.key(): r.perplexity for r in forward},
            {r.key(): r.perplexity for r in reverse},
        )

    def test_cli_reads_mapped_csv_and_runs_one_or_both_benchmarks(self) -> None:
        # Importing benchmark entry points must not require LLM SDKs or a GPU.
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
            (root / "results").mkdir()
            config = PipelineRunner.read_config(
                self.repository() / "configs/acquisition.yaml"
            )
            config.top_level_path = root
            assert config.benchmarks is not None
            stage = config.benchmarks
            assert stage.perplexity is not None
            job = stage.perplexity
            accuracy = stage.accuracy
            stage.accuracy = None
            # Rename/reorder every physical field to verify YAML drives input roles.
            columns: dict[str, str] = job.columns.model_dump()
            renamed = {column: f"saved_{column}" for column in columns.values()}
            with (self.repository() / "tests/fixtures/perplexity.csv").open(
                newline=""
            ) as stream:
                source_rows = list(csv.DictReader(stream))
            with (root / "results/perplexity.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=list(reversed(renamed.values()))
                )
                writer.writeheader()
                writer.writerows(
                    {renamed[key]: value for key, value in row.items()}
                    for row in source_rows
                )
            job.columns = PerplexityInputColumns(
                **{role: renamed[column] for role, column in columns.items()}
            )
            # Two files may hold independent model-run outputs; read both once.
            with (root / "results/second.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(renamed.values()))
                writer.writeheader()
                writer.writerows(
                    {
                        renamed[key]: ("bigger_model" if key == "model" else value)
                        for key, value in row.items()
                    }
                    for row in source_rows
                )
            job.input_files.append(Path("second.csv"))
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            command = [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(path),
                "--modules",
                "perplexity",
            ]
            environment = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            subprocess.run(command, check=True, env=environment, capture_output=True)
            output = root / "benchmarks/perplexity.csv"
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertAlmostEqual(float(rows[0]["perplexity"]), math.exp(1.75))
            self.assertFalse((root / "benchmarks/accuracy.csv").exists())
            before = output.read_bytes()
            repeated = subprocess.run(
                command, check=True, env=environment, capture_output=True, text=True
            )
            self.assertIn("skipping", repeated.stderr)
            self.assertEqual(before, output.read_bytes())
            shutil.copyfile(
                self.repository() / "tests/fixtures/accuracy.csv",
                root / "results/accuracy.csv",
            )
            stage.accuracy = accuracy
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(
                command + ["accuracy"], check=True, env=environment, capture_output=True
            )
            self.assertTrue((root / "benchmarks/accuracy.csv").exists())
            self.assertEqual(before, output.read_bytes())
            # A malformed mapping must fail before creating a benchmark output.
            job.columns.negative_log_likelihood_sum = "missing_nll"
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
