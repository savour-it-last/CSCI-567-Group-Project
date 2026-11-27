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

from src.benchmarks.slmq_infer import (
    InferenceScoreBenchmark,
    InferenceScoreColumns,
    InferenceScoreConfig,
    InferenceScoreInput,
    InferenceScoreRecord,
    InferenceScoreResult,
)
from src.factories.benchmarks import benchmark_menu
from src.pipeline_runner import PipelineRunner
from src.utils import ColumnUtils


class InferenceScoreChecks(unittest.TestCase):
    @staticmethod
    def repository() -> Path:
        return Path(__file__).resolve().parents[1]

    def config(self) -> InferenceScoreConfig:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        assert config.benchmarks.slmq_infer is not None
        return config.benchmarks.slmq_infer

    def records(self) -> list[InferenceScoreRecord]:
        columns: dict[str, str] = self.config().columns.model_dump()
        with (self.repository() / "tests/fixtures/slmq_infer.csv").open(
            newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            ColumnUtils.validate_headers(reader.fieldnames, columns.values())
            return [
                InferenceScoreRecord.model_validate(ColumnUtils.map_row(row, columns))
                for row in reader
            ]

    def test_factory_exposes_proxy_and_measured_tps_separately(self) -> None:
        rows = list(
            benchmark_menu["slmq_infer"].run(
                InferenceScoreInput(config=self.config(), records=self.records())
            )
        )
        self.assertEqual(len(rows), 1)
        result = InferenceScoreResult(**rows[0])
        self.assertEqual(result.score, 2)
        self.assertEqual(result.scaled_score, 200)
        self.assertEqual(result.mean_memory_ratio, 2)
        self.assertEqual(result.mean_size_ratio, 2)
        self.assertEqual(result.mean_tps_ratio, 3)
        self.assertEqual(result.mean_inverse_macs_ratio, 2)
        self.assertTrue(result.complete_cohort)
        config = self.config()
        config.params.efficiency_measure = "tokens_per_second"
        config.params.score_scale = 1
        result = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=self.records())
        )[0]
        self.assertAlmostEqual(result.score, math.sqrt(17 / 3))
        self.assertEqual(result.scaled_score, result.score)
        self.assertEqual(result.mean_efficiency_ratio, 3)

    def test_cohort_scope_and_order_of_averaging_are_configurable(self) -> None:
        records = self.records()
        second = [
            InferenceScoreRecord.model_validate(
                {**row.model_dump(), "model": "bigger_model"}
            )
            for row in self.records()
        ]
        second[1].peak_gpu_memory_bytes /= 2
        second[1].model_size /= 2
        second[1].macs_per_call /= 2
        records.extend(second)
        config = self.config()
        config.params.models.append("bigger_model")
        separate = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=records)
        )
        self.assertEqual([row.score for row in separate], [2, 4])
        config.params.aggregation_scope = "all_models"
        pooled = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=records)
        )[0]
        self.assertIsNone(pooled.model)
        self.assertEqual(pooled.paired_count, 2)
        self.assertAlmostEqual(pooled.score, 3)
        config.params.cohort_aggregation = "rms_all_ratios"
        pooled = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=records)
        )[0]
        self.assertAlmostEqual(pooled.score, math.sqrt(10))
        # The same choices apply across datasets without weighting by token count.
        config.params.models = ["smollm135m"]
        config.params.datasets["other_text"] = "test"
        for row in second:
            row.model = "smollm135m"
            row.dataset = "other_text"
        by_dataset = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=self.records() + second)
        )[0]
        self.assertAlmostEqual(by_dataset.score, math.sqrt(10))

    def test_missing_baselines_duplicates_and_incompatible_pairs_raise(self) -> None:
        records = self.records()
        for invalid in [[], records[:1], records[1:], records + records[:1]]:
            with self.assertRaises(ValueError):
                InferenceScoreBenchmark().calculate(
                    InferenceScoreInput(config=self.config(), records=invalid)
                )
        updates: list[dict[str, object]] = [
            {"batch_size": 2},
            {"sequence_length": 256},
            {"warmup_iterations": 0},
            {"measured_iterations": 1},
            {"processed_tokens": 128},
            {"throughput_aggregation": "total_tokens_over_time"},
            {"protocol_id": "different"},
            {"split": "train"},
            {"model": "unexpected"},
        ]
        for update in updates:
            changed = [
                records[0],
                InferenceScoreRecord.model_validate(
                    {**records[1].model_dump(), **update}
                ),
            ]
            with self.subTest(update=update), self.assertRaises(ValueError):
                InferenceScoreBenchmark().calculate(
                    InferenceScoreInput(config=self.config(), records=changed)
                )

    def test_partial_input_and_cohort_policies_are_explicit(self) -> None:
        config = self.config()
        records = self.records()
        for row in records:
            row.complete_run = False
        with self.assertRaisesRegex(ValueError, "Incomplete inference input"):
            InferenceScoreBenchmark().calculate(
                InferenceScoreInput(config=config, records=records)
            )
        config.params.require_complete_inputs = False
        result = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=records)
        )[0]
        self.assertFalse(result.all_inputs_complete)
        config.params.models.append("bigger_model")
        config.params.aggregation_scope = "all_models"
        with self.assertRaisesRegex(ValueError, "Incomplete inference cohort"):
            InferenceScoreBenchmark().calculate(
                InferenceScoreInput(config=config, records=records)
            )
        config.params.require_complete_cohort = False
        result = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=records)
        )[0]
        self.assertFalse(result.complete_cohort)
        self.assertEqual((result.paired_count, result.expected_paired_count), (1, 2))
        config.params.models.append("bigger_model")
        with self.assertRaisesRegex(ValueError, "models must be unique"):
            InferenceScoreBenchmark().calculate(
                InferenceScoreInput(config=config, records=records)
            )

    def test_invalid_metrics_never_become_zero_or_infinite_scores(self) -> None:
        row = self.records()[0].model_dump()
        for metric in [
            "peak_gpu_memory_bytes",
            "model_size",
            "tokens_per_second",
            "macs_per_call",
        ]:
            for value in [0, -1, float("nan"), float("inf")]:
                with (
                    self.subTest(metric=metric, value=value),
                    self.assertRaises(ValidationError),
                ):
                    InferenceScoreRecord.model_validate({**row, metric: value})
        config = self.config().model_dump()
        with self.assertRaises(ValidationError):
            InferenceScoreConfig.model_validate(
                {
                    **config,
                    "params": {**self.config().params.model_dump(), "models": []},
                }
            )

    def test_protocol_groups_and_record_order_are_independent(self) -> None:
        records = self.records()
        records.extend(
            InferenceScoreRecord.model_validate(
                {**row.model_dump(), "protocol_id": "other_hardware"}
            )
            for row in self.records()
        )
        forward = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=self.config(), records=records)
        )
        reverse = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=self.config(), records=list(reversed(records)))
        )
        self.assertEqual(len(forward), 2)
        self.assertEqual(
            {row.protocol_id: row.model_dump() for row in forward},
            {row.protocol_id: row.model_dump() for row in reverse},
        )

    def test_displayed_table_rows_support_inverse_macs_interpretation(self) -> None:
        # Table 3 memory/size/MAC numbers. TPS and iteration counts are placeholders
        # for arithmetic only: the table does not publish measured TPS values.
        cases = [
            (264.5, 134.52, 17.21, 256.97, 134.52, 3.64, 285.3),
            (264.5, 134.52, 17.21, 179.36, 92.29, 3.64, 298.1),
            (951.91, 494.03, 63.23, 826.24, 494.03, 17.43, 227.2),
        ]
        for base_memory, base_size, base_macs, memory, size, macs, reported in cases:
            records = self.records()
            for row, values in zip(
                records,
                [(base_memory, base_size, base_macs), (memory, size, macs)],
                strict=True,
            ):
                row.peak_gpu_memory_bytes = values[0] * 1000000
                row.model_size = values[1] * 1000000
                row.macs_per_call = values[2] * 1000000000
            result = InferenceScoreBenchmark().calculate(
                InferenceScoreInput(config=self.config(), records=records)
            )[0]
            self.assertAlmostEqual(result.scaled_score, reported, places=1)

    def test_cli_maps_headers_selects_size_and_reopens_inference_output(self) -> None:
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
            inference = stage.inference
            stage.accuracy = None
            stage.perplexity = None
            stage.inference = None
            stage.quantization_cost = None
            stage.slmq_perf = None
            assert stage.slmq_infer is not None
            job = stage.slmq_infer
            columns: dict[str, str] = job.columns.model_dump()
            with (self.repository() / "tests/fixtures/slmq_infer.csv").open(
                newline=""
            ) as stream:
                source_rows = list(csv.DictReader(stream))
            renamed = {column: f"saved_{column}" for column in source_rows[0]}
            job.input_files = []
            for index, row in enumerate(source_rows):
                filename = Path(f"../benchmarks/run_{index}.csv")
                job.input_files.append(filename)
                with (root / "results" / filename).open("w", newline="") as stream:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(reversed(renamed.values()))
                    )
                    writer.writeheader()
                    writer.writerow({renamed[key]: value for key, value in row.items()})
            job.columns = InferenceScoreColumns(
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
                "slmq_infer",
            ]
            environment = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            subprocess.run(command, check=True, env=environment, capture_output=True)
            output = root / "benchmarks/slmq_infer.csv"
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]["scaled_score"]), 200)
            before = output.read_bytes()
            repeated = subprocess.run(
                command, check=True, env=environment, capture_output=True, text=True
            )
            self.assertIn("skipping", repeated.stderr)
            self.assertEqual(before, output.read_bytes())
            job.columns.model_size = renamed["model_parameters"]
            job.params.model_size_measure = "parameter_count"
            job.output_file = Path("parameters.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(command, check=True, env=environment, capture_output=True)
            with (root / "benchmarks/parameters.csv").open(newline="") as stream:
                parameter_rows = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(parameter_rows[0]["score"]), math.sqrt(3))
            self.assertEqual(parameter_rows[0]["model_size_measure"], "parameter_count")
            # The actual producer writes inference.csv, which a new stage reopens.
            stage.inference = inference
            assert stage.inference is not None
            stage.inference.params.warmup_iterations = 1
            stage.inference.params.measured_iterations = 2
            shutil.copyfile(
                self.repository() / "tests/fixtures/inference.csv",
                root / "results/inference.csv",
            )
            job.columns = self.config().columns
            job.input_files = self.config().input_files
            job.params.model_size_measure = "storage_bytes"
            job.params.efficiency_measure = "tokens_per_second"
            job.output_file = Path("chain.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(
                command + ["inference"],
                check=True,
                env=environment,
                capture_output=True,
            )
            with (root / "benchmarks/chain.csv").open(newline="") as stream:
                chain = list(csv.DictReader(stream))
            self.assertEqual(float(chain[0]["score"]), 2)
            stage.inference = None
            job.output_file = Path("replayed.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(command, check=True, env=environment, capture_output=True)
            with (root / "benchmarks/replayed.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), chain)
            job.columns.tokens_per_second = "missing_tps"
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
