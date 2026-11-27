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

from src.benchmarks.inference import (
    InferenceBenchmark,
    InferenceBenchmarkConfig,
    InferenceInput,
    InferenceInputColumns,
    InferenceRecord,
    InferenceResult,
)
from src.factories.benchmarks import benchmark_menu
from src.pipeline_runner import PipelineRunner
from src.utils import ColumnUtils


class InferenceChecks(unittest.TestCase):
    @staticmethod
    def repository() -> Path:
        return Path(__file__).resolve().parents[1]

    def config(self) -> InferenceBenchmarkConfig:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        assert config.benchmarks.inference is not None
        # Tiny fixture only: the main YAML retains the paper's 10/100 settings.
        job = config.benchmarks.inference
        job.params.warmup_iterations = 1
        job.params.measured_iterations = 2
        return job

    def records(self) -> list[InferenceRecord]:
        columns: dict[str, str] = self.config().columns.model_dump()
        with (self.repository() / "tests/fixtures/inference.csv").open(
            newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            ColumnUtils.validate_headers(reader.fieldnames, columns.values())
            return [
                InferenceRecord.model_validate(ColumnUtils.map_row(row, columns))
                for row in reader
            ]

    def test_factory_reports_metrics_and_excludes_warmups(self) -> None:
        rows = list(
            benchmark_menu["inference"].run(
                InferenceInput(config=self.config(), records=self.records())
            )
        )
        baseline, quantized = [InferenceResult(**row) for row in rows]
        self.assertEqual(
            (baseline.measured_iterations, baseline.warmup_iterations), (2, 1)
        )
        self.assertEqual(baseline.processed_tokens, 256)
        self.assertEqual(baseline.total_elapsed_seconds, 2)
        self.assertEqual(baseline.mean_latency_seconds, 1)
        self.assertEqual(baseline.median_latency_seconds, 1)
        self.assertEqual(baseline.min_latency_seconds, 0.5)
        self.assertEqual(baseline.max_latency_seconds, 1.5)
        self.assertEqual(baseline.latency_population_stddev_seconds, 0.5)
        self.assertAlmostEqual(baseline.tokens_per_second, (256 + 128 / 1.5) / 2)
        self.assertEqual(baseline.total_tokens_over_time, 128)
        self.assertNotEqual(baseline.tokens_per_second, baseline.total_tokens_over_time)
        self.assertEqual(baseline.peak_gpu_memory_bytes, 3000)
        self.assertEqual(baseline.model_storage_bytes, 270000000)
        self.assertEqual(baseline.model_parameters, 135000000)
        self.assertEqual(baseline.macs_per_call, 17000000000)
        self.assertAlmostEqual(
            quantized.tokens_per_second, 2 * baseline.tokens_per_second
        )
        self.assertEqual(quantized.peak_gpu_memory_bytes, 1500)

    def test_aggregation_and_zero_warmups_are_configurable(self) -> None:
        config = self.config()
        config.params.throughput_aggregation = "total_tokens_over_time"
        config.params.warmup_iterations = 0
        records = [row for row in self.records() if row.phase == "measured"]
        results = InferenceBenchmark().calculate(
            InferenceInput(config=config, records=records)
        )
        self.assertEqual(results[0].tokens_per_second, 128)
        self.assertEqual(results[1].tokens_per_second, 256)
        self.assertNotEqual(results[0].mean_iteration_tokens_per_second, 128)

    def test_validation_policies_are_configurable(self) -> None:
        config = self.config()
        config.params.require_complete_run = False
        partial = self.records()[:2]
        result = InferenceBenchmark().calculate(
            InferenceInput(config=config, records=partial)
        )[0]
        self.assertFalse(result.complete_run)
        self.assertEqual(result.measured_iterations, 1)
        self.assertEqual(result.expected_measured_iterations, 2)
        self.assertEqual(result.warmup_iterations, 1)
        self.assertEqual(result.tokens_per_second, 256)
        config.params.require_fixed_input = False
        records = self.records()
        records[1].entry_id = "different_window"
        result = InferenceBenchmark().calculate(
            InferenceInput(config=config, records=records)
        )[0]
        self.assertTrue(result.complete_run)
        self.assertFalse(result.require_fixed_input)
        # Partial reporting does not permit duplicate indices or empty measurements.
        with self.assertRaisesRegex(ValueError, "at least one measured"):
            InferenceBenchmark().calculate(
                InferenceInput(config=config, records=self.records()[:1])
            )
        records[2].iteration = records[1].iteration
        with self.assertRaisesRegex(ValueError, "duplicate measured"):
            InferenceBenchmark().calculate(
                InferenceInput(config=config, records=records)
            )

    def test_paper_iteration_counts_are_read_from_yaml(self) -> None:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        job = config.benchmarks.inference
        assert job is not None
        self.assertEqual((job.params.batch_size, job.params.sequence_length), (1, 128))
        self.assertEqual(
            (job.params.warmup_iterations, job.params.measured_iterations), (10, 100)
        )
        template = self.records()[0].model_dump()
        records = [
            InferenceRecord.model_validate(
                {
                    **template,
                    "phase": phase,
                    "iteration": index,
                    "call_id": f"{phase}:{index}",
                    "elapsed_seconds": 1,
                }
            )
            for phase, count in [
                ("warmup", job.params.warmup_iterations),
                ("measured", job.params.measured_iterations),
            ]
            for index in range(count)
        ]
        result = InferenceBenchmark().calculate(
            InferenceInput(config=job, records=records)
        )[0]
        self.assertEqual(result.processed_tokens, 12800)
        self.assertEqual(result.tokens_per_second, 128)

    def test_incomplete_duplicate_and_empty_runs_raise(self) -> None:
        records = self.records()
        for incomplete in [records[1:], records[:-1]]:
            with (
                self.subTest(count=len(incomplete)),
                self.assertRaisesRegex(ValueError, "iterations"),
            ):
                InferenceBenchmark().calculate(
                    InferenceInput(config=self.config(), records=incomplete)
                )
        with self.assertRaisesRegex(ValueError, "Duplicate call"):
            InferenceBenchmark().calculate(
                InferenceInput(config=self.config(), records=records + records[:1])
            )
        records[2].iteration = records[1].iteration
        with self.assertRaisesRegex(ValueError, "duplicate measured"):
            InferenceBenchmark().calculate(
                InferenceInput(config=self.config(), records=records)
            )
        with self.assertRaisesRegex(ValueError, "requires saved"):
            InferenceBenchmark().calculate(
                InferenceInput(config=self.config(), records=[])
            )

    def test_fixed_input_shape_and_static_metadata_are_checked(self) -> None:
        updates: list[dict[str, object]] = [
            {"entry_id": "different_window"},
            {"batch_size": 2},
            {"sequence_length": 256},
            {"processed_tokens": 127},
            {"model_storage_bytes": 1},
            {"model_parameters": 1},
            {"macs": 1},
        ]
        for update in updates:
            records = self.records()
            records[1] = InferenceRecord.model_validate(
                {**records[1].model_dump(), **update}
            )
            with self.subTest(update=update), self.assertRaises(ValueError):
                InferenceBenchmark().calculate(
                    InferenceInput(config=self.config(), records=records)
                )

    def test_invalid_values_raise_before_calculation(self) -> None:
        updates: list[dict[str, object]] = [
            {"elapsed_seconds": 0},
            {"elapsed_seconds": float("nan")},
            {"elapsed_seconds": float("inf")},
            {"elapsed_seconds": -1},
            {"processed_tokens": 0},
            {"iteration": -1},
            {"macs": 1.5},
            {"peak_gpu_memory_bytes": -1},
            {"phase": "ignored"},
        ]
        row = self.records()[0].model_dump()
        for update in updates:
            with self.subTest(update=update), self.assertRaises(ValidationError):
                InferenceRecord.model_validate({**row, **update})

    def test_protocols_and_models_stay_separate(self) -> None:
        records = self.records()
        second = [
            InferenceRecord.model_validate(
                {**row.model_dump(), "model": "bigger_model"}
            )
            for row in records
        ]
        third = [
            InferenceRecord.model_validate(
                {**row.model_dump(), "protocol_id": "other_hardware"}
            )
            for row in records
        ]
        combined = records + second + third
        forward = InferenceBenchmark().calculate(
            InferenceInput(config=self.config(), records=combined)
        )
        reverse = InferenceBenchmark().calculate(
            InferenceInput(config=self.config(), records=list(reversed(combined)))
        )
        self.assertEqual(len(forward), 6)
        self.assertEqual(
            {row.key(): row.model_dump() for row in forward},
            {row.key(): row.model_dump() for row in reverse},
        )

    def test_cli_uses_mapped_files_and_can_select_all_benchmarks(self) -> None:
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
            job = self.config()
            stage.inference = job
            accuracy, perplexity = stage.accuracy, stage.perplexity
            stage.accuracy = stage.perplexity = None
            # Split variants into separate saved-run files and rename/reorder headers.
            columns: dict[str, str] = job.columns.model_dump()
            renamed = {column: f"saved_{column}" for column in columns.values()}
            with (self.repository() / "tests/fixtures/inference.csv").open(
                newline=""
            ) as stream:
                source_rows = list(csv.DictReader(stream))
            for variant in ["fp16", "smoothquant_w8a8"]:
                with (root / f"results/{variant}.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(reversed(renamed.values()))
                    )
                    writer.writeheader()
                    writer.writerows(
                        {renamed[key]: value for key, value in row.items()}
                        for row in source_rows
                        if row["variant"] == variant
                    )
            job.input_files = [Path("fp16.csv"), Path("smoothquant_w8a8.csv")]
            job.columns = InferenceInputColumns(
                **{role: renamed[column] for role, column in columns.items()}
            )
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            command = [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(path),
                "--modules",
                "inference",
            ]
            environment = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            subprocess.run(command, check=True, env=environment, capture_output=True)
            output = root / "benchmarks/inference.csv"
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(float(rows[0]["total_tokens_over_time"]), 128)
            self.assertFalse((root / "benchmarks/accuracy.csv").exists())
            self.assertFalse((root / "benchmarks/perplexity.csv").exists())
            before = output.read_bytes()
            repeated = subprocess.run(
                command, check=True, env=environment, capture_output=True, text=True
            )
            self.assertIn("skipping", repeated.stderr)
            self.assertEqual(before, output.read_bytes())
            stage.accuracy, stage.perplexity = accuracy, perplexity
            for name in ["accuracy", "perplexity"]:
                shutil.copyfile(
                    self.repository() / f"tests/fixtures/{name}.csv",
                    root / f"results/{name}.csv",
                )
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(
                command + ["accuracy", "perplexity"],
                check=True,
                env=environment,
                capture_output=True,
            )
            self.assertTrue((root / "benchmarks/accuracy.csv").exists())
            self.assertTrue((root / "benchmarks/perplexity.csv").exists())
            self.assertEqual(before, output.read_bytes())
            # Missing configured headers and truncated runs never create a report.
            job.output_file = Path("invalid.csv")
            job.columns.elapsed_seconds = "missing_time"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            failed = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Missing configured CSV columns", failed.stderr)
            self.assertFalse((root / "benchmarks/invalid.csv").exists())
            job.columns.elapsed_seconds = renamed[columns["elapsed_seconds"]]
            job.params.measured_iterations += 1
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            failed = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Incomplete", failed.stderr)
            self.assertFalse((root / "benchmarks/invalid.csv").exists())


if __name__ == "__main__":
    unittest.main()
