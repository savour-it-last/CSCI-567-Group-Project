from pathlib import Path
from typing import Literal

from pydantic import BaseModel, NonNegativeInt, PositiveInt, field_validator

from base import BaseModelRunner, TokenUsage
from src.benchmarks.inference import InferenceInputColumns, InferenceRecord
from src.experiments.text import TextInputConfig
from src.model_runners.forward import ForwardInput, ForwardOutput
from src.models.base import BaseEntryExperiment, ModelBundle
from src.models.benchmark import RunIdentity
from src.observers.environment import ObservationSettings


class InferenceExecutionConfig(BaseModel):
    variant: str
    protocol_id: str
    output_file: Path
    skip_completed_calls: bool
    # Counts measured calls; profiling and per-process warmups are also saved.
    record_limit: PositiveInt | None = None
    batch_size: PositiveInt
    sequence_length: PositiveInt
    warmup_iterations: NonNegativeInt
    measured_iterations: PositiveInt
    input_token_offset: NonNegativeInt
    text_separator: str
    add_special_tokens: bool
    use_cache: bool
    storage_patterns: list[str]
    observer: ObservationSettings
    output_columns: InferenceInputColumns


class InferenceConfig(TextInputConfig):
    execution: InferenceExecutionConfig | None = None


InferencePhase = Literal["profile", "warmup", "measured"]


class InferenceEntry(RunIdentity):
    call_id: str
    entry_id: str
    run_signature: str
    session_id: str
    phase: InferencePhase
    iteration: NonNegativeInt
    token_ids: list[NonNegativeInt]
    model_storage_bytes: PositiveInt
    macs: NonNegativeInt


class InferenceCallResult(InferenceRecord):
    run_signature: str
    flops: PositiveInt | None

    @field_validator("flops", mode="before")
    @classmethod
    def parse_flops(cls, value: object) -> object:
        return None if value == "" else value


class InferenceExperiment(BaseEntryExperiment[InferenceEntry, InferenceCallResult]):
    def __init__(self, settings: InferenceExecutionConfig) -> None:
        self.settings = settings

    def execute(
        self, model: ModelBundle, model_runner: BaseModelRunner, entry: InferenceEntry
    ) -> InferenceCallResult:
        if len(entry.token_ids) != self.settings.sequence_length:
            raise ValueError("Inference input length differs from configured shape")
        output = model_runner.run(
            model,
            ForwardInput(
                token_ids=entry.token_ids,
                batch_size=self.settings.batch_size,
                profile=entry.phase == "profile",
                macs=entry.macs,
                use_cache=self.settings.use_cache,
                synchronize_device=self.settings.observer.synchronize_device,
                collect_gpu_peak_memory="gpu_memory" in self.settings.observer.metrics,
            ),
            TokenUsage(),
        )
        if not isinstance(output, ForwardOutput):
            raise TypeError("InferenceExperiment requires the forward runner")
        return InferenceCallResult(
            **entry.model_dump(exclude={"token_ids", "macs"}),
            batch_size=self.settings.batch_size,
            sequence_length=self.settings.sequence_length,
            processed_tokens=self.settings.batch_size * self.settings.sequence_length,
            elapsed_seconds=output.elapsed_seconds,
            peak_gpu_memory_bytes=output.peak_gpu_memory_bytes,
            model_parameters=output.model_parameters,
            macs=output.macs,
            flops=output.flops,
        )
