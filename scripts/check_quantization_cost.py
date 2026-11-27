import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from pydantic import ValidationError

from src.benchmarks.quantization_cost import (
    QuantizationCostBenchmark,
    QuantizationCostBenchmarkConfig,
    QuantizationCostInput,
    QuantizationCostInputColumns,
    QuantizationCostRecord,
    QuantizationCostResult,
)
from src.factories.benchmarks import benchmark_menu
from src.pipeline_runner import PipelineRunner
from src.utils import ColumnUtils


class QuantizationCostChecks(unittest.TestCase):
    @staticmethod
    def repository() -> Path:
        return Path(__file__).resolve().parents[1]

    def config(self) -> QuantizationCostBenchmarkConfig:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        assert config.benchmarks.quantization_cost is not None
        return config.benchmarks.quantization_cost

    def records(self) -> list[QuantizationCostRecord]:
        columns: dict[str, str] = self.config().columns.model_dump()
        with (self.repository() / "tests/fixtures/quantization_cost.csv").open(
            newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            ColumnUtils.validate_headers(reader.fieldnames, columns.values())
            return [
                QuantizationCostRecord.model_validate(ColumnUtils.map_row(row, columns))
                for row in reader
            ]

    def test_factory_reports_each_method_independently(self) -> None:
        rows = list(
            benchmark_menu["quantization_cost"].run(
                QuantizationCostInput(config=self.config(), records=self.records())
            )
        )
        results = [QuantizationCostResult(**row) for row in rows]
        self.assertEqual([row.quantization_seconds for row in results], [120, 720, 840])
        self.assertEqual(
            [row.peak_gpu_memory_bytes for row in results],
            [800000000, 2800000000, 1600000000],
        )
        self.assertTrue(
            all(row.complete_run and row.repetitions == 1 for row in results)
        )
        self.assertTrue(
            all(row.dataset == "wikitext2" and row.split == "train" for row in results)
        )

    def test_repeated_runs_and_partial_policy_are_configurable(self) -> None:
        template = self.records()[0].model_dump()
        records = [
            QuantizationCostRecord.model_validate(
                {
                    **template,
                    "call_id": f"quantization:{index}",
                    "repetition": index,
                    "elapsed_seconds": duration,
                    "peak_gpu_memory_bytes": memory,
                }
            )
            for index, (duration, memory) in enumerate(
                [(10, 100), (20, 300), (90, 200)]
            )
        ]
        config = self.config()
        config.params.expected_repetitions = 3
        result = QuantizationCostBenchmark().calculate(
            QuantizationCostInput(config=config, records=records)
        )[0]
        self.assertEqual(result.quantization_seconds, 40)
        self.assertEqual(result.total_elapsed_seconds, 120)
        self.assertEqual(result.median_elapsed_seconds, 20)
        self.assertEqual(
            (result.min_elapsed_seconds, result.max_elapsed_seconds), (10, 90)
        )
        self.assertEqual(result.peak_gpu_memory_bytes, 300)
        config.params.time_aggregation = "median"
        result = QuantizationCostBenchmark().calculate(
            QuantizationCostInput(config=config, records=records)
        )[0]
        self.assertEqual(result.quantization_seconds, 20)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            QuantizationCostBenchmark().calculate(
                QuantizationCostInput(config=config, records=records[:2])
            )
        config.params.require_complete_run = False
        result = QuantizationCostBenchmark().calculate(
            QuantizationCostInput(config=config, records=records[:2])
        )[0]
        self.assertFalse(result.complete_run)
        self.assertEqual((result.repetitions, result.expected_repetitions), (2, 3))
        # Partial reporting still rejects a gap, duplicate index, or excess rows.
        for invalid in [
            records[1:],
            [
                records[0],
                QuantizationCostRecord.model_validate(
                    {**records[1].model_dump(), "repetition": 0}
                ),
            ],
        ]:
            with self.assertRaisesRegex(ValueError, "repetitions"):
                QuantizationCostBenchmark().calculate(
                    QuantizationCostInput(config=config, records=invalid)
                )
        config.params.expected_repetitions = 2
        with self.assertRaisesRegex(ValueError, "repetitions"):
            QuantizationCostBenchmark().calculate(
                QuantizationCostInput(config=config, records=records)
            )

    def test_duplicate_calls_and_empty_inputs_raise(self) -> None:
        records = self.records()
        with self.assertRaisesRegex(ValueError, "Duplicate call"):
            QuantizationCostBenchmark().calculate(
                QuantizationCostInput(
                    config=self.config(), records=records + records[:1]
                )
            )
        with self.assertRaisesRegex(ValueError, "requires saved"):
            QuantizationCostBenchmark().calculate(
                QuantizationCostInput(config=self.config(), records=[])
            )

    def test_invalid_measurements_and_settings_raise(self) -> None:
        template = self.records()[0].model_dump()
        updates: list[dict[str, object]] = [
            {"elapsed_seconds": 0},
            {"elapsed_seconds": -1},
            {"elapsed_seconds": float("nan")},
            {"elapsed_seconds": float("inf")},
            {"peak_gpu_memory_bytes": -1},
            {"peak_gpu_memory_bytes": 1.5},
            {"repetition": -1},
            {"call_id": ""},
        ]
        for update in updates:
            with self.subTest(update=update), self.assertRaises(ValidationError):
                QuantizationCostRecord.model_validate({**template, **update})
        for params in [
            {
                "expected_repetitions": 0,
                "require_complete_run": True,
                "time_aggregation": "mean",
            },
            {
                "expected_repetitions": 1,
                "require_complete_run": True,
                "time_aggregation": "sum",
            },
        ]:
            with self.assertRaises(ValidationError):
                QuantizationCostBenchmarkConfig.model_validate(
                    {**self.config().model_dump(), "params": params}
                )

    def test_models_datasets_and_protocols_are_not_combined(self) -> None:
        records = self.records()
        for update in [
            {"model": "bigger_model"},
            {"dataset": "other_calibration_data"},
            {"protocol_id": "other_hardware"},
        ]:
            records.extend(
                QuantizationCostRecord.model_validate({**row.model_dump(), **update})
                for row in self.records()
            )
        forward = QuantizationCostBenchmark().calculate(
            QuantizationCostInput(config=self.config(), records=records)
        )
        reverse = QuantizationCostBenchmark().calculate(
            QuantizationCostInput(config=self.config(), records=list(reversed(records)))
        )
        self.assertEqual(len(forward), 12)
        self.assertEqual(
            {row.key(): row.model_dump() for row in forward},
            {row.key(): row.model_dump() for row in reverse},
        )

    def test_cli_maps_separate_run_files_without_model_dependencies(self) -> None:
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
            assert stage.quantization_cost is not None
            job = stage.quantization_cost
            stage.accuracy = None
            stage.perplexity = None
            stage.inference = None
            columns: dict[str, str] = job.columns.model_dump()
            renamed = {column: f"observed_{column}" for column in columns.values()}
            with (self.repository() / "tests/fixtures/quantization_cost.csv").open(
                newline=""
            ) as stream:
                source_rows = list(csv.DictReader(stream))
            job.input_files = []
            # Each file represents one variant; rename and reverse ALL headers.
            for index, row in enumerate(source_rows):
                filename = Path(f"method_{index}.csv")
                job.input_files.append(filename)
                with (root / "results" / filename).open("w", newline="") as stream:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(reversed(renamed.values()))
                    )
                    writer.writeheader()
                    writer.writerow({renamed[key]: value for key, value in row.items()})
            job.columns = QuantizationCostInputColumns(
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
                "quantization_cost",
            ]
            environment = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            subprocess.run(command, check=True, env=environment, capture_output=True)
            output = root / "benchmarks/quantization_cost.csv"
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(
                [float(row["quantization_seconds"]) for row in rows], [120, 720, 840]
            )
            before = output.read_bytes()
            repeated = subprocess.run(
                command, check=True, env=environment, capture_output=True, text=True
            )
            self.assertIn("skipping", repeated.stderr)
            self.assertEqual(before, output.read_bytes())
            self.assertEqual(
                sorted(p.name for p in (root / "benchmarks").iterdir()),
                ["quantization_cost.csv"],
            )
            job.output_file = Path("invalid.csv")
            job.columns.peak_gpu_memory_bytes = "missing_peak"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            failed = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Missing configured CSV columns", failed.stderr)
            self.assertFalse((root / "benchmarks/invalid.csv").exists())
            job.columns.peak_gpu_memory_bytes = renamed[
                columns["peak_gpu_memory_bytes"]
            ]
            job.params.expected_repetitions = 2
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            failed = subprocess.run(
                command, check=False, env=environment, capture_output=True, text=True
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Incomplete", failed.stderr)
            self.assertFalse((root / "benchmarks/invalid.csv").exists())


if __name__ == "__main__":
    unittest.main()
