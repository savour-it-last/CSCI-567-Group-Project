from pathlib import Path
from typing import Literal

from pydantic import BaseModel, NonNegativeInt, PositiveInt

from base import BaseModelRunner, TokenUsage
from src.benchmarks.quantization_cost import (
    QuantizationCostInputColumns,
    QuantizationCostRecord,
)
from src.experiments.text import TextInputConfig
from src.model_runners.quantization import QuantizationOutput
from src.models.base import BaseEntryExperiment, ModelBundle
from src.models.benchmark import RunIdentity
from src.models.quantization import QuantizationRequest
from src.observers.environment import ObservationSettings


class QuantizationCostExecutionConfig(BaseModel):
    quantizer: str
    variant: str
    protocol_id: str
    output_file: Path
    artifacts_path: Path
    artifact_name: Path
    skip_completed_calls: bool
    record_limit: PositiveInt | None = None
    repetitions: PositiveInt
    calibration_record_limit: PositiveInt | None
    drop_blank_text: bool
    minimum_text_characters: NonNegativeInt = 0
    calibration_shuffle_seed: NonNegativeInt | None = None
    observer: ObservationSettings
    output_columns: QuantizationCostInputColumns


class QuantizationCostConfig(TextInputConfig):
    execution: QuantizationCostExecutionConfig


class QuantizationCostEntry(RunIdentity):
    call_id: str
    entry_id: str
    run_signature: str
    repetition: NonNegativeInt
    artifact_path: Path
    calibration_texts: list[str]


class QuantizationCostCallResult(QuantizationCostRecord):
    entry_id: str
    run_signature: str
    artifact_path: Path
    measurement_scope: Literal["in_process", "subprocess"]
    measurement_process_id: PositiveInt
    measurement_device: str
    measurement_torch_version: str


class QuantizationCostExperiment(
    BaseEntryExperiment[QuantizationCostEntry, QuantizationCostCallResult]
):
    def execute(
        self,
        model: ModelBundle,
        model_runner: BaseModelRunner,
        entry: QuantizationCostEntry,
    ) -> QuantizationCostCallResult:
        output = model_runner.run(
            model,
            QuantizationRequest(
                repetition=entry.repetition,
                artifact_path=entry.artifact_path,
                calibration_texts=entry.calibration_texts,
            ),
            TokenUsage(),
        )
        if not isinstance(output, QuantizationOutput):
            raise TypeError("Quantization cost requires a measured quantizer runner")
        measurement = output.measurement
        if measurement.artifact_path != entry.artifact_path:
            raise ValueError(
                "Quantizer returned an artifact outside its requested destination"
            )
        return QuantizationCostCallResult(
            **entry.model_dump(exclude={"calibration_texts"}),
            elapsed_seconds=measurement.elapsed_seconds,
            peak_gpu_memory_bytes=measurement.peak_gpu_memory_bytes,
            measurement_scope=measurement.measurement_scope,
            measurement_process_id=measurement.measurement_process_id,
            measurement_device=measurement.measurement_device,
            measurement_torch_version=measurement.measurement_torch_version,
        )
