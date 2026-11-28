from collections.abc import Generator
from math import fsum
from pathlib import Path
from statistics import fmean, median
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


class QuantizationCostRecord(RunIdentity):
    """One completed quantization invocation, including calibration/optimization."""

    call_id: Annotated[str, Field(min_length=1)]
    repetition: NonNegativeInt
    elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    peak_gpu_memory_bytes: NonNegativeInt | None

    @field_validator("peak_gpu_memory_bytes", mode="before")
    @classmethod
    def parse_memory(cls, value: object) -> object:
        return None if value == "" else value


class QuantizationCostInputColumns(BaseModel):
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    call_id: str
    repetition: str
    elapsed_seconds: str
    peak_gpu_memory_bytes: str


class QuantizationCostParameters(BaseModel):
    expected_repetitions: PositiveInt
    require_complete_run: bool
    require_gpu_memory: bool = True
    time_aggregation: Literal["mean", "median"]


class QuantizationCostBenchmarkConfig(BaseModel):
    # Optional benchmark-only projection of the observer CSV; no experiment schema changes.
    process_rss_column: str | None = None
    input_files: list[Path]
    output_file: Path
    columns: QuantizationCostInputColumns
    params: QuantizationCostParameters


class QuantizationCostInput(BaseModel):
    process_rss_records: list[ProcessRSSRecord] = Field(default_factory=list)
    config: QuantizationCostBenchmarkConfig
    records: list[QuantizationCostRecord]


class QuantizationCostResult(RunIdentity):
    # Maximum of call-end RSS samples, not a process lifetime/within-call peak.
    max_end_process_rss_bytes: PositiveInt | None = None
    repetitions: PositiveInt
    expected_repetitions: PositiveInt
    complete_run: bool
    time_aggregation: str
    quantization_seconds: Annotated[FiniteFloat, Field(gt=0)]
    total_elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    mean_elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    median_elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    min_elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    max_elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    peak_gpu_memory_bytes: NonNegativeInt | None


class QuantizationCostBenchmark(BaseBenchmark):
    """Summarize saved observer measurements; never perform quantization or I/O."""

    def calculate(self, data: QuantizationCostInput) -> list[QuantizationCostResult]:
        if not data.records:
            raise ValueError("Quantization cost requires saved measurements")
        rss = MemoryUtils.index_rss(
            data.process_rss_records, {(row.key(), row.call_id) for row in data.records}
        )
        groups: dict[RunKey, list[QuantizationCostRecord]] = {}
        calls: set[tuple[RunKey, str]] = set()
        for row in data.records:
            if (
                data.config.params.require_gpu_memory
                and row.peak_gpu_memory_bytes is None
            ):
                raise ValueError(
                    "GPU peak memory is required by this quantization protocol"
                )
            call = (row.key(), row.call_id)
            if call in calls:
                raise ValueError(f"Duplicate call ID: {row.call_id}")
            calls.add(call)
            groups.setdefault(row.key(), []).append(row)

        params = data.config.params
        results: list[QuantizationCostResult] = []
        for key, records in groups.items():
            indices = sorted(row.repetition for row in records)
            if (
                indices != list(range(len(records)))
                or len(records) > params.expected_repetitions
                or (
                    params.require_complete_run
                    and len(records) != params.expected_repetitions
                )
            ):
                raise ValueError(
                    "Incomplete, duplicate, or extra quantization repetitions"
                )
            durations = [row.elapsed_seconds for row in records]
            mean_time = fmean(durations)
            median_time = median(durations)
            results.append(
                QuantizationCostResult(
                    max_end_process_rss_bytes=MemoryUtils.maximum_observed(
                        [rss.get((row.key(), row.call_id)) for row in records]
                    ),
                    **key._asdict(),
                    repetitions=len(records),
                    expected_repetitions=params.expected_repetitions,
                    complete_run=len(records) == params.expected_repetitions,
                    time_aggregation=params.time_aggregation,
                    quantization_seconds=(
                        mean_time if params.time_aggregation == "mean" else median_time
                    ),
                    total_elapsed_seconds=fsum(durations),
                    mean_elapsed_seconds=mean_time,
                    median_elapsed_seconds=median_time,
                    min_elapsed_seconds=min(durations),
                    max_elapsed_seconds=max(durations),
                    peak_gpu_memory_bytes=max(
                        (
                            row.peak_gpu_memory_bytes
                            for row in records
                            if row.peak_gpu_memory_bytes is not None
                        ),
                        default=None,
                    ),
                )
            )
        return results

    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        if not isinstance(input_data, QuantizationCostInput):
            raise TypeError("QuantizationCostBenchmark requires QuantizationCostInput")
        for result in self.calculate(input_data):
            yield result.model_dump()
