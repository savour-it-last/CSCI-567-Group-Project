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

from src.benchmarks.slmq_quant import (
    QuantizationScoreBenchmark,
    QuantizationScoreColumns,
    QuantizationScoreConfig,
    QuantizationScoreInput,
    QuantizationScoreRecord,
    QuantizationScoreResult,
)
from src.factories.benchmarks import benchmark_menu
from src.pipeline_runner import PipelineRunner
from src.utils import ColumnUtils


class QuantizationScoreChecks(unittest.TestCase):
    @staticmethod
    def repository() -> Path:
        return Path(__file__).resolve().parents[1]

    def config(self) -> QuantizationScoreConfig:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.benchmarks is not None
        assert config.benchmarks.slmq_quant is not None
        return config.benchmarks.slmq_quant

    def records(self) -> list[QuantizationScoreRecord]:
        columns: dict[str, str] = self.config().columns.model_dump()
        with (self.repository() / "tests/fixtures/slmq_quant.csv").open(
            newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            ColumnUtils.validate_headers(reader.fieldnames, columns.values())
            return [
                QuantizationScoreRecord.model_validate(
                    ColumnUtils.map_row(row, columns)
                )
                for row in reader
            ]

    def test_factory_normalizes_with_independent_time_and_memory_maxima(self) -> None:
        rows = list(
            benchmark_menu["slmq_quant"].run(
                QuantizationScoreInput(config=self.config(), records=self.records())
            )
        )
        smooth, omni, spin = [QuantizationScoreResult(**row) for row in rows]
        self.assertAlmostEqual(smooth.score, math.sqrt(8.5))
        self.assertEqual(omni.score, 2)
        self.assertAlmostEqual(spin.score, math.sqrt(8.5))
        self.assertEqual((smooth.mean_time_ratio, smooth.mean_memory_ratio), (4, 1))
        self.assertEqual(
            (smooth.min_reference_seconds, smooth.max_reference_seconds), (40, 40)
        )
        self.assertEqual(
            (smooth.min_reference_memory_bytes, smooth.max_reference_memory_bytes),
            (400, 400),
        )
        self.assertTrue(all(row["complete_cohort"] for row in rows))
        self.assertGreater(smooth.scaled_score, 100)
        config = self.config()
        config.params.score_scale = 1
        config.params.variants = ["omniquant_w8a8"]
        only = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=self.records()[1:2])
        )[0]
        self.assertEqual(
            only.scaled_score, 1
        )  # References are the configured set, not hardcoded numbers.

    def test_scope_normalization_and_order_of_averaging(self) -> None:
        first = self.records()
        second = [
            QuantizationScoreRecord.model_validate(
                {**row.model_dump(), "model": "bigger_model"}
            )
            for row in self.records()
        ]
        second[0].quantization_seconds = 20
        config = self.config()
        config.params.models.append("bigger_model")
        separate = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=first + second)
        )
        self.assertEqual(len(separate), 6)
        config.params.aggregation_scope = "all_models"
        mean = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=first + second)
        )[0]
        self.assertIsNone(mean.model)
        self.assertEqual(mean.paired_count, 2)
        self.assertAlmostEqual(mean.score, math.sqrt(5))  # Mean ratios: 3 and 1.
        config.params.cohort_aggregation = "rms_all_ratios"
        rms = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=first + second)
        )[0]
        self.assertAlmostEqual(rms.score, math.sqrt(5.5))
        for row in second:
            row.quantization_seconds *= 10
            row.peak_gpu_memory_bytes *= 10
        local = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=first + second)
        )[0]
        self.assertAlmostEqual(local.score, rms.score)
        config.params.normalization_scope = "global"
        global_score = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=first + second)
        )[0]
        self.assertGreater(global_score.score, local.score)
        self.assertEqual(global_score.max_reference_seconds, 400)
        self.assertEqual(global_score.max_reference_memory_bytes, 4000)

    def test_partial_cohort_and_input_policies(self) -> None:
        records = self.records()[:-1]
        config = self.config()
        with self.assertRaisesRegex(ValueError, "Incomplete quantization comparison"):
            QuantizationScoreBenchmark().calculate(
                QuantizationScoreInput(config=config, records=records)
            )
        config.params.require_complete_cohort = False
        result = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=records)
        )[0]
        self.assertFalse(result.complete_cohort)
        self.assertEqual(result.max_reference_seconds, 20)
        self.assertEqual(result.expected_variant_count, 3)
        self.assertEqual(result.min_reference_variant_count, 2)
        records[0].complete_run = False
        with self.assertRaisesRegex(ValueError, "Incomplete quantization input"):
            QuantizationScoreBenchmark().calculate(
                QuantizationScoreInput(config=config, records=records)
            )
        config.params.require_complete_inputs = False
        partial = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=records)
        )
        self.assertTrue(all(not row.all_inputs_complete for row in partial))
        # Missing an entire model is detected, not mistaken for a complete cohort.
        config = self.config()
        config.params.models.append("bigger_model")
        with self.assertRaisesRegex(ValueError, "Incomplete quantization comparison"):
            QuantizationScoreBenchmark().calculate(
                QuantizationScoreInput(config=config, records=self.records())
            )

    def test_empty_duplicate_unselected_and_incompatible_summaries_raise(self) -> None:
        records = self.records()
        for invalid in [[], records + records[:1]]:
            with self.assertRaises(ValueError):
                QuantizationScoreBenchmark().calculate(
                    QuantizationScoreInput(config=self.config(), records=invalid)
                )
        updates: list[dict[str, object]] = [
            {"variant": "fp16"},
            {"model": "unexpected"},
            {"dataset": "other"},
            {"split": "test"},
            {"repetitions": 2},
            {"time_aggregation": "median"},
        ]
        for update in updates:
            changed = [
                QuantizationScoreRecord.model_validate(
                    {**records[0].model_dump(), **update}
                ),
                *records[1:],
            ]
            with self.subTest(update=update), self.assertRaises(ValueError):
                QuantizationScoreBenchmark().calculate(
                    QuantizationScoreInput(config=self.config(), records=changed)
                )
        config = self.config()
        config.params.variants.append(config.params.variants[0])
        with self.assertRaisesRegex(ValueError, "must be unique"):
            QuantizationScoreBenchmark().calculate(
                QuantizationScoreInput(config=config, records=records)
            )

    def test_zero_negative_and_nonfinite_costs_raise(self) -> None:
        row = self.records()[0].model_dump()
        for metric in ["quantization_seconds", "peak_gpu_memory_bytes"]:
            for value in [0, -1, float("nan"), float("inf")]:
                with (
                    self.subTest(metric=metric, value=value),
                    self.assertRaises(ValidationError),
                ):
                    QuantizationScoreRecord.model_validate({**row, metric: value})
        with self.assertRaises(ValidationError):
            QuantizationScoreConfig.model_validate(
                {
                    **self.config().model_dump(),
                    "params": {**self.config().params.model_dump(), "variants": []},
                }
            )

    def test_protocols_and_record_order_do_not_change_reference_pools(self) -> None:
        records = self.records()
        other = [
            QuantizationScoreRecord.model_validate(
                {
                    **row.model_dump(),
                    "protocol_id": "different_hardware",
                    "quantization_seconds": row.quantization_seconds * 10,
                }
            )
            for row in self.records()
        ]
        records.extend(other)
        forward = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=self.config(), records=records)
        )
        reverse = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(
                config=self.config(), records=list(reversed(records))
            )
        )
        self.assertEqual(len(forward), 6)
        self.assertEqual(
            {(row.protocol_id, row.variant): row.model_dump() for row in forward},
            {(row.protocol_id, row.variant): row.model_dump() for row in reverse},
        )

    def test_table_four_arithmetic_and_reported_rounding_limits(self) -> None:
        # Published minutes and MB are converted for arithmetic only. Repetition
        # metadata is synthetic; this is not recovered execution output.
        smol = [(2.02, 828.31), (12.63, 2769.60), (14.17, 1558.56)]
        qwen = [(2.2, 2254.33), (17.03, 3713.23), (13.05, 3398.21)]
        records = [
            QuantizationScoreRecord.model_validate(
                {
                    **row.model_dump(),
                    "model": model,
                    "quantization_seconds": values[0] * 60,
                    "peak_gpu_memory_bytes": values[1] * 1000000,
                }
            )
            for model, table in [("smollm135m", smol), ("qwen05b", qwen)]
            for row, values in zip(self.records(), table, strict=True)
        ]
        config = self.config()
        config.params.models.append("qwen05b")
        results = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=records)
        )
        by_run = {(row.model, row.variant): row.scaled_score for row in results}
        self.assertAlmostEqual(
            by_run[("smollm135m", "omniquant_w8a8")], 106.3, places=1
        )
        self.assertAlmostEqual(by_run[("qwen05b", "smoothquant_w8a8")], 559.6, places=1)
        self.assertEqual(by_run[("qwen05b", "omniquant_w8a8")], 100)
        self.assertAlmostEqual(
            by_run[("smollm135m", "smoothquant_w8a8")], 549.4920763374281
        )
        # Do not tweak formulas to force the displayed 549.4 from rounded inputs.
        self.assertNotAlmostEqual(
            by_run[("smollm135m", "smoothquant_w8a8")], 549.4, places=1
        )

    def test_cli_maps_files_and_reopens_production_cost_summary(self) -> None:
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
            cost = stage.quantization_cost
            stage.accuracy = None
            stage.perplexity = None
            stage.inference = None
            stage.quantization_cost = None
            stage.slmq_perf = None
            stage.slmq_infer = None
            assert stage.slmq_quant is not None
            job = stage.slmq_quant
            columns: dict[str, str] = job.columns.model_dump()
            renamed = {column: f"saved_{column}" for column in columns.values()}
            with (self.repository() / "tests/fixtures/slmq_quant.csv").open(
                newline=""
            ) as stream:
                source_rows = list(csv.DictReader(stream))
            job.input_files = []
            for index, row in enumerate(source_rows):
                filename = Path(f"../benchmarks/method_{index}.csv")
                job.input_files.append(filename)
                with (root / "results" / filename).open("w", newline="") as stream:
                    writer = csv.DictWriter(
                        stream, fieldnames=list(reversed(renamed.values()))
                    )
                    writer.writeheader()
                    writer.writerow({renamed[key]: value for key, value in row.items()})
            job.columns = QuantizationScoreColumns(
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
                "slmq_quant",
            ]
            environment = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            subprocess.run(command, check=True, env=environment, capture_output=True)
            output = root / "benchmarks/slmq_quant.csv"
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertAlmostEqual(float(rows[0]["score"]), math.sqrt(8.5))
            before = output.read_bytes()
            repeated = subprocess.run(
                command, check=True, env=environment, capture_output=True, text=True
            )
            self.assertIn("skipping", repeated.stderr)
            self.assertEqual(before, output.read_bytes())
            stage.quantization_cost = cost
            shutil.copyfile(
                self.repository() / "tests/fixtures/quantization_cost.csv",
                root / "results/quantization_cost.csv",
            )
            job.columns = self.config().columns
            job.input_files = self.config().input_files
            job.output_file = Path("chain.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(
                command + ["quantization_cost"],
                check=True,
                env=environment,
                capture_output=True,
            )
            with (root / "benchmarks/chain.csv").open(newline="") as stream:
                chain = list(csv.DictReader(stream))
            self.assertAlmostEqual(
                float(chain[0]["score"]), math.sqrt((7**2 + 3.5**2) / 2)
            )
            stage.quantization_cost = None
            job.output_file = Path("replayed.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            subprocess.run(command, check=True, env=environment, capture_output=True)
            with (root / "benchmarks/replayed.csv").open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), chain)
            job.columns.quantization_seconds = "missing_seconds"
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
