import csv
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from typing import Any, Literal, cast, get_args
from unittest.mock import MagicMock, patch

import yaml
from pydantic import BaseModel, ValidationError

from base import TokenUsage
from scripts import check_accuracy_experiment
from scripts.check_accuracy_experiment import (
    ObserverFixture,
    ScoringFixture,
)
from scripts.csv_checks import CSVChecks
from src.model_runners.likelihood import LikelihoodOutput
from src.models.observation import (
    ObservationColumns,
    ObservationMetric,
    ObservationMetrics,
)
from src.observers.environment import (
    EnvironmentObserver,
    MetadataSettings,
    ObservationSettings,
)
from src.pipeline_runner import ExperimentCSV, PipelineRunner
from src.pipelines.observation import (
    GrowingCSVWriter,
    ObservationMetadataPipelineRunner,
)


class SignallingObserver(EnvironmentObserver):
    def __init__(self, device: str, settings: ObservationSettings) -> None:
        super().__init__(device, settings)
        self.reading_ready = Event()
        self.fail_periodic = False

    def start(self) -> None:
        self.reading_ready.clear()
        super().start()

    def _sample(self, phase: Literal["start", "sample", "end"]) -> None:
        if phase == "sample" and self.fail_periodic:
            self.reading_ready.set()
            raise ValueError("synthetic sensor failure")
        super()._sample(phase)
        if phase == "sample":
            self.reading_ready.set()


class DelayedScoringFixture(ScoringFixture):
    def __init__(
        self, path: Path, observer: SignallingObserver, fail_on: int | None = None
    ) -> None:
        super().__init__(path, fail_on=fail_on)
        self.observer = observer

    def run(
        self, model: Any, input_data: Any, token_usage: TokenUsage
    ) -> LikelihoodOutput:
        if not self.observer.reading_ready.wait(2):
            raise TimeoutError("Sampling worker did not run during the fixture call")
        with self.path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        # The current call has readings in memory, but no partial result row.
        if self.observer.settings.sampling_interval_seconds is not None:
            assert any(
                value.phase == "sample"
                for value in list(self.observer.samples.values())
            )
        assert all(row["call_id"] != f"q1:choice:{len(rows)}" for row in rows)
        return super().run(model, input_data, token_usage)


class MinimalResult(BaseModel):
    call_id: str
    run_signature: str
    score: int


class SyntheticNVMLError(Exception):
    pass


class ObservationChecks(unittest.TestCase):
    def observer(
        self, device: str = "cpu"
    ) -> tuple[SignallingObserver, ObserverFixture]:
        fixture = ObserverFixture(device)
        settings = ObservationSettings(
            synchronize_device=True,
            reset_cuda_peak_memory=True,
            sampling_interval_seconds=0.005,
            metrics=["process_memory", "gpu_memory"],
        )
        with patch(
            "src.observers.environment.import_module",
            side_effect={
                "torch": fixture.torch,
                "psutil": fixture.observer.psutil,
            }.__getitem__,
        ):
            observer = SignallingObserver(device, settings)
        return observer, fixture

    def test_periodic_records_return_together_without_midcall_gpu_synchronization(
        self,
    ) -> None:
        observer, fixture = self.observer("cuda:0")
        observer.start()
        self.assertTrue(observer.reading_ready.wait(2))
        records = list(observer.stop().values())
        self.assertEqual(records[0].phase, "start")
        self.assertEqual(records[-1].phase, "end")
        self.assertTrue(any(row.phase == "sample" for row in records))
        self.assertEqual(
            [row.sample_index for row in records], list(range(len(records)))
        )
        self.assertTrue(
            all(
                a.elapsed_seconds <= b.elapsed_seconds
                for a, b in zip(records, records[1:], strict=False)
            )
        )
        fixture.torch.cuda.synchronize.assert_has_calls(
            [unittest.mock.call("cuda:0"), unittest.mock.call("cuda:0")]
        )
        self.assertEqual(fixture.torch.cuda.synchronize.call_count, 2)
        self.assertFalse(
            next(row for row in records if row.phase == "sample").device_synchronized
        )
        self.assertIsNone(observer.started)
        self.assertIsNone(observer._executor)

    def test_worker_errors_propagate_and_cleanup_runs(self) -> None:
        observer, _ = self.observer()
        observer.fail_periodic = True
        observer.start()
        self.assertTrue(observer.reading_ready.wait(2))
        with self.assertRaisesRegex(ValueError, "synthetic sensor failure"):
            observer.stop()
        self.assertIsNone(observer.started)
        self.assertIsNone(observer._executor)

    def test_only_selected_metrics_are_read(self) -> None:
        fixture = ObserverFixture()
        fixture.observer.settings.metrics = ["process_memory"]
        fixture.observer.start()
        values = list(fixture.observer.stop().values())
        self.assertEqual(values[-1].process_rss_bytes, 100)
        self.assertEqual(values[-1].process_vms_bytes, 200)
        self.assertIsNone(values[-1].cpu_usage)
        fixture.observer.process.cpu_percent.assert_not_called()
        fixture.observer.process.cpu_times.assert_not_called()
        fixture.observer.process.num_threads.assert_not_called()

    def test_cpu_summary_has_independent_whole_call_counter(self) -> None:
        fixture = ObserverFixture()
        fixture.observer.process.cpu_percent.return_value = 12.5
        whole = MagicMock()
        whole.cpu_percent.return_value = 37.5
        fixture.observer._call_process = whole
        fixture.observer.start()
        values = fixture.observer.stop()
        self.assertIsNone(next(iter(values.values())).cpu_usage)
        end = list(values.values())[-1]
        self.assertEqual(end.cpu_usage, 12.5)
        self.assertEqual(end.call_cpu_usage, 37.5)
        result = MinimalResult(call_id="q1", run_signature="test", score=1)
        row = ExperimentCSV.row(result, values, {}, fixture.observer.settings)
        self.assertEqual(row["end_cpu_usage"], 37.5)

    def test_unavailable_metrics_record_null_or_raise_as_configured(self) -> None:
        fixture = ObserverFixture()
        fixture.observer.settings.metrics = ["gpu_utilization", "gpu_power"]
        fixture.observer.start()
        end = list(fixture.observer.stop().values())[-1]
        self.assertIsNone(end.gpu_usage)
        self.assertIsNone(end.gpu_power_watts)
        self.assertIn("unsupported_device=cpu", end.unavailable_metrics)
        fixture.observer.settings.unavailable_metrics = "error"
        with self.assertRaisesRegex(RuntimeError, "gpu_utilization unavailable"):
            fixture.observer.start()
        self.assertIsNone(fixture.observer.started)

    def test_nvml_sensor_units_capabilities_and_device_selection(self) -> None:
        fixture = ObserverFixture("cuda:0")
        observer = fixture.observer
        observer.settings.metrics = [
            "gpu_utilization",
            "gpu_memory_io",
            "gpu_temperature",
            "gpu_power",
            "gpu_clock",
        ]
        nvml = MagicMock()
        nvml.NVMLError = SyntheticNVMLError
        observer._nvml = cast(ModuleType, nvml)
        fixture.torch.cuda.utilization.return_value = 70
        fixture.torch.cuda.memory_usage.return_value = 40
        fixture.torch.cuda.temperature.return_value = 65
        fixture.torch.cuda.power_draw.return_value = 145000
        fixture.torch.cuda.clock_rate.return_value = 1200
        observer.start()
        end = list(observer.stop().values())[-1]
        self.assertEqual(
            (end.gpu_usage, end.gpu_memory_io_percent, end.gpu_temperature_celsius),
            (70, 40, 65),
        )
        self.assertEqual(end.gpu_power_watts, 145)
        self.assertEqual(end.gpu_clock_mhz, 1200)
        fixture.torch.cuda.power_draw.assert_called_with("cuda:0")
        fixture.torch.cuda.clock_rate.return_value = None
        fixture.torch.cuda.power_draw.side_effect = SyntheticNVMLError(
            "unsupported sensor"
        )
        observer.start()
        end = list(observer.stop().values())[-1]
        self.assertIsNone(end.gpu_power_watts)
        self.assertIsNone(end.gpu_clock_mhz)
        self.assertIn("sensor returned no value", end.unavailable_metrics)
        self.assertIn("unsupported sensor", end.unavailable_metrics)
        fixture.torch.cuda.power_draw.side_effect = ValueError("programming bug")
        with self.assertRaisesRegex(ValueError, "programming bug"):
            observer.start()

    def test_cuda_metadata_captures_hardware_driver_and_runtime(self) -> None:
        fixture = ObserverFixture("cuda:0")
        fixture.torch.cuda.get_device_properties.return_value = SimpleNamespace(
            name="Synthetic GPU",
            total_memory=80000,
            major=8,
            minor=0,
            uuid="GPU-synthetic",
        )
        fixture.torch.version.cuda = "synthetic-cuda"
        nvml = MagicMock()
        nvml.NVMLError = SyntheticNVMLError
        nvml.nvmlSystemGetDriverVersion.return_value = b"synthetic-driver"
        with patch(
            "src.observers.environment.import_module",
            side_effect={"pynvml": nvml}.__getitem__,
        ):
            values = fixture.observer.metadata_values()
        self.assertEqual(values["hardware.gpu_name"], "Synthetic GPU")
        self.assertEqual(values["hardware.gpu_total_memory_bytes"], "80000")
        self.assertEqual(values["hardware.gpu_compute_capability"], "8.0")
        self.assertEqual(values["hardware.gpu_uuid"], "GPU-synthetic")
        self.assertEqual(values["hardware.nvidia_driver"], "synthetic-driver")
        self.assertEqual(values["software.cuda_runtime"], "synthetic-cuda")

    def test_validation_and_metric_catalog(self) -> None:
        for field in ({"sampling_interval_seconds": 0}, {"metrics": ["made_up"]}):
            with self.assertRaises(ValidationError):
                ObservationSettings(
                    synchronize_device=True, reset_cuda_peak_memory=True, **field
                )
        self.assertEqual(
            set(ObservationColumns.GROUPS), set(get_args(ObservationMetric))
        )
        for fields in ObservationColumns.GROUPS.values():
            self.assertTrue(set(fields).issubset(ObservationMetrics.model_fields))
        fixture = ObserverFixture()
        fixture.observer.settings.metrics = ["cpu_usage"]
        fixture.observer.process.cpu_percent.return_value = float("nan")
        fixture.observer.start()
        with self.assertRaises(ValidationError):
            fixture.observer.stop()
        self.assertIsNone(fixture.observer.started)

    def readings(self, periodic: int) -> dict[datetime, ObservationMetrics]:
        start = datetime(2026, 11, 27, tzinfo=timezone.utc)
        rows: dict[datetime, ObservationMetrics] = {}
        for index in range(periodic + 2):
            phase: Literal["start", "sample", "end"] = (
                "start" if index == 0 else "end" if index == periodic + 1 else "sample"
            )
            rows[start + timedelta(seconds=index)] = ObservationMetrics(
                environment_id="env",
                sample_index=index,
                phase=phase,
                device="cpu",
                device_synchronized=False,
                elapsed_seconds=float(index),
                process_rss_bytes=100 + index,
            )
        return rows

    def test_flat_one_call_rows_expand_and_resume_without_changing_prior_values(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calls.csv"
            settings = ObservationSettings(
                synchronize_device=False,
                reset_cuda_peak_memory=False,
                sampling_interval_seconds=1,
                metrics=["process_memory"],
            )
            header = ExperimentCSV.header(MinimalResult, {})
            writer = GrowingCSVWriter(path, header)
            first = MinimalResult(call_id="first", run_signature="signature", score=1)
            writer.write(ExperimentCSV.row(first, self.readings(1), {}, settings))
            with path.open(newline="") as stream:
                original = list(csv.DictReader(stream))[0]
            second = MinimalResult(call_id="second", run_signature="signature", score=2)
            writer.write(ExperimentCSV.row(second, self.readings(3), {}, settings))
            with path.open(newline="") as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved), 2)
            self.assertTrue(
                all(saved[0][key] == value for key, value in original.items())
            )
            self.assertEqual(saved[0]["second_3_process_rss_bytes"], "")
            self.assertEqual(saved[1]["second_3_process_rss_bytes"], "103")
            self.assertIn("second_1_timestamp", saved[0])
            self.assertNotIn("second_1_gpu_usage", saved[0])
            self.assertEqual(
                set(ExperimentCSV.read(path, MinimalResult, {}, header, "signature")),
                {"first", "second"},
            )
            before = path.read_bytes()
            with (
                patch(
                    "src.pipelines.observation.os.replace",
                    side_effect=OSError("synthetic disk error"),
                ),
                self.assertRaisesRegex(OSError, "disk error"),
            ):
                writer.write({**second.model_dump(), "second_4_timestamp": "new"})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(temp).glob("*.tmp")), [])

    def test_subsecond_columns_and_actual_elapsed_values(self) -> None:
        settings = ObservationSettings(
            synchronize_device=False,
            reset_cuda_peak_memory=False,
            sampling_interval_seconds=0.1,
            metrics=["process_memory"],
        )
        row = ExperimentCSV.row(
            MinimalResult(call_id="call", run_signature="test", score=1),
            self.readings(2),
            {},
            settings,
        )
        self.assertEqual(row["sample_2_elapsed_seconds"], 2)
        self.assertNotIn("second_2_elapsed_seconds", row)

    def test_pipeline_groups_samples_with_each_result_and_retries_only_failed_call(
        self,
    ) -> None:
        case = check_accuracy_experiment.AccuracyExperimentChecks(
            methodName="test_single_question_live_write_observation_and_real_benchmark"
        )
        case.setUp()
        self.addCleanup(case.doCleanups)
        observer, fixture = self.observer()
        fixture.observer = observer
        case.job.observer = observer.settings
        scoring = DelayedScoringFixture(case.path, observer, fail_on=2)
        with self.assertRaisesRegex(RuntimeError, "synthetic scoring failure"):
            case.run_pipeline(scoring, fixture)
        first = case.saved()
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["sample_1_process_rss_bytes"], "100")
        self.assertFalse(
            any("observations" in path.name for path in case.root.glob("results/*"))
        )
        resumed = DelayedScoringFixture(case.path, observer)
        case.run_pipeline(resumed, fixture)
        complete = case.saved()
        self.assertEqual(len(complete), 2)
        self.assertEqual(len(resumed.calls), 1)
        CSVChecks.preserved(first, complete)

    def test_metadata_selection_versions_allowlist_and_flat_config_snapshot(
        self,
    ) -> None:
        fixture = ObserverFixture()
        fixture.observer.settings.metadata = MetadataSettings(
            hardware=False,
            model=False,
            source=False,
            package_versions=["PyYAML", "missing-test-package"],
            environment_variables=["OBSERVATION_TEST_ALLOW"],
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                {"OBSERVATION_TEST_ALLOW": "yes", "OTHER_SECRET": "not included"},
            ),
        ):
            config = PipelineRunner.read_config(
                Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
            )
            config.top_level_path = Path(temp)
            fixture.observer.settings.files.environment_file = Path(
                "custom/environment.csv"
            )
            model = MagicMock()
            model.parameters.side_effect = AssertionError("model metadata disabled")
            from src.models.base import ModelBundle

            bundle = ModelBundle(
                model, MagicMock(), Path(temp), Path(temp), "cpu", "float16"
            )
            with patch(
                "src.pipelines.observation.subprocess.run",
                side_effect=AssertionError("source metadata disabled"),
            ):
                ObservationMetadataPipelineRunner.write(
                    config,
                    Path(temp) / "result.csv",
                    fixture.observer.settings,
                    fixture.observer,
                    bundle,
                )
            with (Path(temp) / "custom/environment.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["environment_id"], fixture.observer.environment_id)
            self.assertTrue(rows[0]["software.package.PyYAML"])
            self.assertEqual(rows[0]["software.package.missing-test-package"], "")
            self.assertEqual(rows[0]["environment.OBSERVATION_TEST_ALLOW"], "yes")
            self.assertFalse(
                any("OTHER_SECRET" in key or "hardware." in key for key in rows[0])
            )
            self.assertEqual(
                yaml.safe_load(rows[0]["config.resolved_yaml"])["top_level_path"],
                str(Path(temp)),
            )
            fixture.observer.settings.metadata.package_versions = "all"
            self.assertTrue(
                fixture.observer.metadata_values()["software.package.pyyaml"]
            )
