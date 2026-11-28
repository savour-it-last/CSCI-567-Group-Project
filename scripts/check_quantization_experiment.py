import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml
from datasets import Dataset, DatasetDict

from scripts.check_accuracy_experiment import ObserverFixture
from src.datasets.dataset_downloader import DatasetDownloader
from src.model_runners.quantization import QuantizationModelRunner
from src.models.base import BaseMeasuredQuantizer, ModelBundle
from src.models.model_downloader import ModelDownloader
from src.models.quantization import QuantizationMeasurement, QuantizationRequest
from src.pipeline_runner import (
    PipelineCLI,
    PipelineRunner,
    QuantizationCostPipelineRunner,
)


class MeasuredQuantizerFixture(BaseMeasuredQuantizer):
    """Synthetic backend for dispatch/persistence tests; never registered in the CLI."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.requests: list[QuantizationRequest] = []
        self.fail_on: int | None = None
        self.expected_saved = 0
        self.publish = True

    def quantize(
        self, model: ModelBundle, request: QuantizationRequest
    ) -> QuantizationMeasurement:
        with self.output.open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == self.expected_saved
        self.requests.append(request)
        if len(self.requests) == self.fail_on:
            raise RuntimeError("synthetic quantization failure")
        if self.publish:
            request.artifact_path.write_text(
                "synthetic artifact, not a quantized model"
            )
        self.expected_saved += 1
        return QuantizationMeasurement(
            artifact_path=request.artifact_path,
            elapsed_seconds=1.5,
            peak_gpu_memory_bytes=1234,
            measurement_scope="subprocess",
            measurement_process_id=9999,
            measurement_device="synthetic_cuda",
            measurement_torch_version="synthetic_torch",
        )


class QuantizationExperimentChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
        )
        self.config.top_level_path = self.root
        source = self.config.experiments.quantization_cost
        assert source is not None
        self.job = source.execution
        self.job.repetitions = 2
        self.job.calibration_record_limit = 2
        self.job.minimum_text_characters = 0
        self.job.calibration_shuffle_seed = None
        self.path = self.root / self.job.output_file
        self.backend = MeasuredQuantizerFixture(self.path)
        self.bundle = ModelBundle(
            MagicMock(), MagicMock(), self.root, self.root, "cpu", "float16"
        )
        self.datasets = PipelineRunner(
            self.config, ModelDownloader(), DatasetDownloader()
        )
        DatasetDict(
            {
                "train": Dataset.from_list(
                    [
                        {"text": ""},
                        {"text": "first"},
                        {"text": "second"},
                        {"text": "third"},
                    ]
                )
            }
        ).save_to_disk(str(self.root / "datasets/wikitext2"))

    def run_pipeline(self, observer: ObserverFixture | None = None) -> int:
        selected = observer or ObserverFixture()
        with patch(
            "src.pipeline_runner.ModelLoadingPipelineRunner.load_full",
            return_value=self.bundle,
        ) as load:
            QuantizationCostPipelineRunner(
                self.config,
                self.datasets,
                QuantizationModelRunner(self.backend),
                selected.observer,
            ).run()
        return load.call_count

    def rows(self) -> list[dict[str, str]]:
        with self.path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_cli_measures_full_models_before_loading_selected_artifact(self) -> None:
        # Dispatch test only. Real model execution is checked by the retained E2E run.
        assert self.config.model_loading is not None
        selected = Path("checkpoints/repetition_0/checkpoint")
        self.config.model_loading.quantized_path = selected
        calls = MagicMock()
        with (
            patch.object(
                sys,
                "argv",
                [
                    "pipeline",
                    "--config",
                    "unused.yaml",
                    "--modules",
                    "experiment_quantization_cost",
                    "load",
                ],
            ),
            patch.object(PipelineRunner, "read_config", return_value=self.config),
            patch.object(PipelineRunner, "run"),
            patch(
                "src.factories.measured_quantizers.MeasuredQuantizerFactory.create"
            ) as factory,
            patch("src.pipeline_runner.QuantizationCostPipelineRunner") as cost,
            patch("src.pipeline_runner.ModelLoadingPipelineRunner") as loader,
            patch("src.pipeline_runner.EnvironmentObserver"),
            patch("builtins.print"),
        ):
            loader.return_value.run.return_value = self.bundle
            calls.attach_mock(cost.return_value.run, "cost")
            calls.attach_mock(loader.return_value.run, "load")
            PipelineCLI().run()
            measured_config = factory.call_args.args[1]
            self.assertIsNone(measured_config.model_loading.quantized_path)
            self.assertIsNot(measured_config, self.config)
            self.assertEqual([call[0] for call in calls.mock_calls], ["cost", "load"])
        self.assertEqual(self.config.model_loading.quantized_path, selected)

    def test_one_repetition_then_resume_next_with_backend_measurements_and_benchmark(
        self,
    ) -> None:
        self.assertEqual(self.run_pipeline(), 1)
        before = self.path.read_bytes()
        self.assertEqual(
            self.backend.requests[0].calibration_texts, ["first", "second"]
        )
        self.assertEqual(self.run_pipeline(), 1)
        self.assertTrue(self.path.read_bytes().startswith(before))
        rows = self.rows()
        self.assertEqual([r["repetition"] for r in rows], ["0", "1"])
        self.assertEqual(rows[0]["quantization_peak_bytes"], "1234")
        self.assertEqual(rows[0]["measurement_scope"], "subprocess")
        self.assertEqual(rows[0]["measurement_process_id"], "9999")
        self.assertEqual(rows[0]["end_device"], "cpu")
        self.assertTrue(all(r["start_timestamp"] and r["end_timestamp"] for r in rows))
        self.assertEqual(self.run_pipeline(), 0)
        assert (
            self.config.benchmarks is not None
            and self.config.benchmarks.quantization_cost is not None
        )
        self.config.benchmarks.quantization_cost.params.expected_repetitions = 2
        self.config.run.modules = ["quantization_cost"]
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        subprocess.run(
            [sys.executable, "-m", "src.pipeline_runner", "--config", str(path)],
            check=True,
            capture_output=True,
        )
        with (self.root / "benchmarks/quantization_cost.csv").open(
            newline=""
        ) as stream:
            report = list(csv.DictReader(stream))[0]
        self.assertEqual(report["quantization_seconds"], "1.5")
        self.assertEqual(report["peak_gpu_memory_bytes"], "1234")

    def test_failure_retries_only_missing_repetition_and_reloads_baseline(self) -> None:
        self.job.record_limit = None
        self.backend.fail_on = 2
        observer = ObserverFixture()
        with self.assertRaisesRegex(RuntimeError, "synthetic quantization failure"):
            self.run_pipeline(observer)
        self.assertIsNone(observer.observer.started)
        self.assertEqual(len(self.rows()), 1)
        self.backend.fail_on = None
        self.assertEqual(self.run_pipeline(), 1)
        self.assertEqual([r.repetition for r in self.backend.requests], [0, 1, 1])
        self.assertEqual(len(self.rows()), 2)

    def test_existing_unmeasured_artifact_warns_without_fabricating_cost(self) -> None:
        artifact = (
            self.root
            / self.job.artifacts_path
            / "repetition_0"
            / self.job.artifact_name
        )
        artifact.parent.mkdir(parents=True)
        artifact.write_text("preexisting artifact")
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.run_pipeline(), 0)
        self.assertEqual(self.backend.requests, [])
        self.assertFalse(self.path.exists())

    def test_changed_settings_and_missing_artifact_are_rejected(self) -> None:
        self.backend.publish = False
        with self.assertRaises(FileNotFoundError):
            self.run_pipeline()
        self.assertEqual(self.rows(), [])
        self.backend.publish = True
        self.backend.expected_saved = 0
        self.run_pipeline()
        self.job.calibration_record_limit = 1
        with self.assertRaisesRegex(ValueError, "settings or dataset differ"):
            self.run_pipeline()

    def test_unimplemented_backend_fails_before_loading_or_downloading(self) -> None:
        self.job.quantizer = "not_implemented"
        self.config.run.modules = ["experiment_quantization_cost"]
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        result = subprocess.run(
            [sys.executable, "-m", "src.pipeline_runner", "--config", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "Measured quantizer 'not_implemented' is not implemented", result.stderr
        )
        self.assertFalse(self.path.exists())
        self.assertFalse((self.root / "models").exists())

    def test_configured_shuffle_and_changed_sampling_protocol(self) -> None:
        self.job.calibration_shuffle_seed = 42
        self.run_pipeline()
        self.assertEqual(
            self.backend.requests[0].calibration_texts, ["third", "second"]
        )
        self.job.calibration_shuffle_seed = 43
        with self.assertRaisesRegex(ValueError, "settings or dataset differ"):
            self.run_pipeline()
