from collections.abc import Generator
from math import fsum
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    field_validator,
)

from base import BaseBenchmark
from src.models.benchmark import ProcessRSSRecord, RunIdentity, RunKey
from src.utils import MemoryUtils


class InferenceRecord(RunIdentity):
    """One saved forward call; timings are seconds, sizes and memory are bytes."""

    call_id: Annotated[str, Field(min_length=1)]
    entry_id: Annotated[str, Field(min_length=1)]
    session_id: str = "legacy"
    phase: Literal["profile", "warmup", "measured"]
    iteration: NonNegativeInt
    batch_size: PositiveInt
    sequence_length: PositiveInt
    processed_tokens: PositiveInt
    elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    peak_gpu_memory_bytes: NonNegativeInt | None
    model_storage_bytes: PositiveInt
    model_parameters: PositiveInt
    macs: PositiveInt

    @field_validator("peak_gpu_memory_bytes", mode="before")
    @classmethod
    def parse_memory(cls, value: object) -> object:
        return None if value == "" else value


class InferenceInputColumns(BaseModel):
    session_id: str | None = None
    # Values name physical CSV headers; the logical roles stay stable.
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    call_id: str
    entry_id: str
    phase: str
    iteration: str
    batch_size: str
    sequence_length: str
    processed_tokens: str
    elapsed_seconds: str
    peak_gpu_memory_bytes: str
    model_storage_bytes: str
    model_parameters: str
    macs: str


class InferenceParameters(BaseModel):
    batch_size: PositiveInt
    sequence_length: PositiveInt
    warmup_iterations: NonNegativeInt
    measured_iterations: PositiveInt
    require_fixed_input: bool
    require_gpu_memory: bool = True
    require_complete_run: bool
    throughput_aggregation: Literal["mean_iteration", "total_tokens_over_time"]


class InferenceBenchmarkConfig(BaseModel):
    # Optional benchmark-only projection of the observer CSV; no experiment schema changes.
    process_rss_column: str | None = None
    input_files: list[Path]
    output_file: Path
    columns: InferenceInputColumns
    params: InferenceParameters


class InferenceInput(BaseModel):
    process_rss_records: list[ProcessRSSRecord] = Field(default_factory=list)
    config: InferenceBenchmarkConfig
    records: list[InferenceRecord]


class InferenceResult(RunIdentity):
    # Maximum of call-end RSS samples, not a process lifetime/within-call peak.
    max_end_process_rss_bytes: PositiveInt | None = None
    batch_size: PositiveInt
    sequence_length: PositiveInt
    warmup_iterations: NonNegativeInt
    measured_iterations: PositiveInt
    expected_warmup_iterations: NonNegativeInt
    expected_measured_iterations: PositiveInt
    complete_run: bool
    require_fixed_input: bool
    processed_tokens: PositiveInt
    total_elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    mean_latency_seconds: Annotated[FiniteFloat, Field(gt=0)]
    median_latency_seconds: Annotated[FiniteFloat, Field(gt=0)]
    min_latency_seconds: Annotated[FiniteFloat, Field(gt=0)]
    max_latency_seconds: Annotated[FiniteFloat, Field(gt=0)]
    latency_population_stddev_seconds: Annotated[FiniteFloat, Field(ge=0)]
    throughput_aggregation: str
    tokens_per_second: Annotated[FiniteFloat, Field(gt=0)]
    mean_iteration_tokens_per_second: Annotated[FiniteFloat, Field(gt=0)]
    total_tokens_over_time: Annotated[FiniteFloat, Field(gt=0)]
    peak_gpu_memory_bytes: NonNegativeInt | None
    model_storage_bytes: PositiveInt
    model_parameters: PositiveInt
    macs_per_call: PositiveInt


class InferenceBenchmark(BaseBenchmark):
    """Summarize saved measurements without loading models or opening files."""

    @staticmethod
    def _validate_run(
        records: list[InferenceRecord], params: InferenceParameters
    ) -> list[InferenceRecord]:
        first = records[0]
        measured = [row for row in records if row.phase == "measured"]
        indices = sorted(row.iteration for row in measured)
        if (
            indices != list(range(len(indices)))
            or len(indices) > params.measured_iterations
            or (
                params.require_complete_run
                and len(indices) != params.measured_iterations
            )
        ):
            raise ValueError("Incomplete or duplicate measured iterations")
        sessions = {row.session_id for row in records if row.phase != "profile"}
        for session in sessions:
            warmups = sorted(
                row.iteration
                for row in records
                if row.session_id == session and row.phase == "warmup"
            )
            has_measurements = any(row.session_id == session for row in measured)
            if (
                warmups != list(range(len(warmups)))
                or len(warmups) > params.warmup_iterations
                or (
                    (params.require_complete_run or session != "legacy")
                    and has_measurements
                    and len(warmups) != params.warmup_iterations
                )
            ):
                raise ValueError("Incomplete or duplicate warmup iterations")
        profiles = [row for row in records if row.phase == "profile"]
        if len(profiles) > 1 or any(row.iteration != 0 for row in profiles):
            raise ValueError("Duplicate or invalid profile call")
        for row in records:
            if params.require_gpu_memory and row.peak_gpu_memory_bytes is None:
                raise ValueError("GPU peak memory is required by this protocol")
            if params.require_fixed_input and row.entry_id != first.entry_id:
                raise ValueError("Inference requires one fixed input window per run")
            if (
                row.batch_size != params.batch_size
                or row.sequence_length != params.sequence_length
                or row.processed_tokens != params.batch_size * params.sequence_length
            ):
                raise ValueError(
                    "Input shape or processed token count differs from config"
                )
            if (
                row.model_storage_bytes != first.model_storage_bytes
                or row.model_parameters != first.model_parameters
                or row.macs != first.macs
            ):
                raise ValueError(
                    "Inconsistent storage, parameter count, or MACs within run"
                )
        measured = [row for row in records if row.phase == "measured"]
        if not measured:
            raise ValueError("Inference requires at least one measured call")
        return measured

    def calculate(self, data: InferenceInput) -> list[InferenceResult]:
        if not data.records:
            raise ValueError("Inference requires saved call measurements")
        rss = MemoryUtils.index_rss(
            data.process_rss_records, {(row.key(), row.call_id) for row in data.records}
        )
        groups: dict[RunKey, list[InferenceRecord]] = {}
        calls: set[tuple[RunKey, str]] = set()
        for row in data.records:
            call = (row.key(), row.call_id)
            if call in calls:
                raise ValueError(f"Duplicate call ID: {row.call_id}")
            calls.add(call)
            groups.setdefault(row.key(), []).append(row)

        params = data.config.params
        results: list[InferenceResult] = []
        for key, records in groups.items():
            measured = self._validate_run(records, params)
            latencies = [row.elapsed_seconds for row in measured]
            elapsed = fsum(latencies)
            tokens = sum(row.processed_tokens for row in measured)
            mean_tps = fmean(
                row.processed_tokens / row.elapsed_seconds for row in measured
            )
            pooled_tps = tokens / elapsed
            first = measured[0]
            warmups = sum(row.phase == "warmup" for row in records)
            results.append(
                InferenceResult(
                    max_end_process_rss_bytes=MemoryUtils.maximum_observed(
                        [rss.get((row.key(), row.call_id)) for row in measured]
                    ),
                    **key._asdict(),
                    batch_size=params.batch_size,
                    sequence_length=params.sequence_length,
                    warmup_iterations=warmups,
                    measured_iterations=len(measured),
                    expected_warmup_iterations=params.warmup_iterations
                    * len({row.session_id for row in measured}),
                    expected_measured_iterations=params.measured_iterations,
                    complete_run=(
                        all(
                            sum(
                                row.phase == "warmup" and row.session_id == session
                                for row in records
                            )
                            == params.warmup_iterations
                            for session in {row.session_id for row in measured}
                        )
                        and len(measured) == params.measured_iterations
                    ),
                    require_fixed_input=params.require_fixed_input,
                    processed_tokens=tokens,
                    total_elapsed_seconds=elapsed,
                    mean_latency_seconds=fmean(latencies),
                    median_latency_seconds=median(latencies),
                    min_latency_seconds=min(latencies),
                    max_latency_seconds=max(latencies),
                    latency_population_stddev_seconds=pstdev(latencies),
                    throughput_aggregation=params.throughput_aggregation,
                    tokens_per_second=(
                        mean_tps
                        if params.throughput_aggregation == "mean_iteration"
                        else pooled_tps
                    ),
                    mean_iteration_tokens_per_second=mean_tps,
                    total_tokens_over_time=pooled_tps,
                    peak_gpu_memory_bytes=max(
                        (
                            row.peak_gpu_memory_bytes
                            for row in measured
                            if row.peak_gpu_memory_bytes is not None
                        ),
                        default=None,
                    ),
                    model_storage_bytes=first.model_storage_bytes,
                    model_parameters=first.model_parameters,
                    macs_per_call=first.macs,
                )
            )
        return results

    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        if not isinstance(input_data, InferenceInput):
            raise TypeError("InferenceBenchmark requires InferenceInput")
        for result in self.calculate(input_data):
            yield result.model_dump()
