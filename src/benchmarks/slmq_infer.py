from collections.abc import Generator
from math import hypot, sqrt
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
)

from base import BaseBenchmark
from src.models.benchmark import RunIdentity, RunKey


class InferenceScoreRecord(RunIdentity):
    """One saved inference summary; all three resource/throughput values are positive."""

    batch_size: PositiveInt
    sequence_length: PositiveInt
    warmup_iterations: NonNegativeInt
    measured_iterations: PositiveInt
    processed_tokens: PositiveInt
    throughput_aggregation: Annotated[str, Field(min_length=1)]
    complete_run: bool
    memory_bytes: Annotated[
        FiniteFloat,
        Field(
            gt=0, validation_alias=AliasChoices("memory_bytes", "peak_gpu_memory_bytes")
        ),
    ]
    model_size: Annotated[FiniteFloat, Field(gt=0)]
    tokens_per_second: Annotated[FiniteFloat, Field(gt=0)]
    macs_per_call: Annotated[FiniteFloat, Field(gt=0)]


class InferenceScoreColumns(BaseModel):
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    batch_size: str
    sequence_length: str
    warmup_iterations: str
    measured_iterations: str
    processed_tokens: str
    throughput_aggregation: str
    complete_run: str
    memory_bytes: str = Field(
        validation_alias=AliasChoices("memory_bytes", "peak_gpu_memory_bytes")
    )
    model_size: str
    tokens_per_second: str
    macs_per_call: str


class InferenceScoreParameters(BaseModel):
    memory_measure: Literal["cuda_allocator_peak", "max_end_process_rss_proxy"] = (
        "cuda_allocator_peak"
    )
    baseline_variant: Annotated[str, Field(min_length=1)]
    models: Annotated[list[str], Field(min_length=1)]
    datasets: Annotated[dict[str, str], Field(min_length=1)]
    require_complete_cohort: bool
    require_complete_inputs: bool
    aggregation_scope: Literal["per_model", "all_models"]
    cohort_aggregation: Literal["mean_ratios_then_rms", "rms_all_ratios"]
    efficiency_measure: Literal["tokens_per_second", "inverse_macs"]
    model_size_measure: Literal["storage_bytes", "parameter_count"]
    score_scale: Annotated[FiniteFloat, Field(gt=0)]


class InferenceScoreConfig(BaseModel):
    input_files: list[Path]
    output_file: Path
    columns: InferenceScoreColumns
    params: InferenceScoreParameters


class InferenceScoreInput(BaseModel):
    config: InferenceScoreConfig
    records: list[InferenceScoreRecord]


class InferenceScoreKey(NamedTuple):
    model: str | None
    variant: str
    protocol_id: str


class InferenceScoreResult(BaseModel):
    memory_measure: Literal["cuda_allocator_peak", "max_end_process_rss_proxy"]
    score_name: Literal["slmq_infer", "slmq_infer_cpu_proxy"]
    model: str | None
    variant: str
    protocol_id: str
    baseline_variant: str
    batch_size: PositiveInt
    sequence_length: PositiveInt
    throughput_aggregation: str
    aggregation_scope: str
    cohort_aggregation: str
    efficiency_measure: str
    model_size_measure: str
    paired_count: PositiveInt
    expected_paired_count: PositiveInt
    complete_cohort: bool
    all_inputs_complete: bool
    mean_memory_ratio: Annotated[FiniteFloat, Field(gt=0)]
    mean_size_ratio: Annotated[FiniteFloat, Field(gt=0)]
    mean_tps_ratio: Annotated[FiniteFloat, Field(gt=0)]
    mean_inverse_macs_ratio: Annotated[FiniteFloat, Field(gt=0)]
    mean_efficiency_ratio: Annotated[FiniteFloat, Field(gt=0)]
    score: Annotated[FiniteFloat, Field(gt=0)]
    scaled_score: Annotated[FiniteFloat, Field(gt=0)]


class InferenceScoreBenchmark(BaseBenchmark):
    """Calculate SLMQ_infer using saved summaries only; no execution or file I/O."""

    @staticmethod
    def _index(data: InferenceScoreInput) -> dict[RunKey, InferenceScoreRecord]:
        if not data.records:
            raise ValueError("SLMQ_infer requires saved inference summaries")
        params = data.config.params
        if len(params.models) != len(set(params.models)):
            raise ValueError("Configured models must be unique")
        records: dict[RunKey, InferenceScoreRecord] = {}
        for row in data.records:
            if row.model not in params.models or row.dataset not in params.datasets:
                raise ValueError("Unconfigured inference model or dataset")
            if row.split != params.datasets[row.dataset]:
                raise ValueError(f"Unexpected inference split: {row.dataset}")
            if params.require_complete_inputs and not row.complete_run:
                raise ValueError("Incomplete inference input")
            if row.key() in records:
                raise ValueError(f"Duplicate inference summary: {row.key()}")
            records[row.key()] = row
        return records

    def calculate(self, data: InferenceScoreInput) -> list[InferenceScoreResult]:
        params = data.config.params
        indexed = self._index(data)
        groups: dict[
            InferenceScoreKey, list[tuple[InferenceScoreRecord, InferenceScoreRecord]]
        ] = {}
        cohorts: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for run_key, row in indexed.items():
            if run_key.variant == params.baseline_variant:
                continue
            baseline_key = run_key._replace(variant=params.baseline_variant)
            if baseline_key not in indexed:
                raise ValueError(f"Missing matching inference baseline: {baseline_key}")
            baseline = indexed[baseline_key]
            if (
                row.batch_size != baseline.batch_size
                or row.sequence_length != baseline.sequence_length
                or row.warmup_iterations != baseline.warmup_iterations
                or row.measured_iterations != baseline.measured_iterations
                or row.processed_tokens != baseline.processed_tokens
                or row.throughput_aggregation != baseline.throughput_aggregation
            ):
                raise ValueError(
                    "Inference baseline shape, counts, or aggregation differ"
                )
            model = run_key.model if params.aggregation_scope == "per_model" else None
            score_key = InferenceScoreKey(model, run_key.variant, run_key.protocol_id)
            groups.setdefault(score_key, []).append((row, baseline))
            cohorts.setdefault((run_key.variant, run_key.protocol_id), set()).add(
                (run_key.model, run_key.dataset)
            )
        if not groups:
            raise ValueError("SLMQ_infer requires at least one nonbaseline variant")
        expected = {
            (model, dataset) for model in params.models for dataset in params.datasets
        }
        if params.require_complete_cohort and any(
            cohort != expected for cohort in cohorts.values()
        ):
            raise ValueError("Incomplete inference cohort")

        results: list[InferenceScoreResult] = []
        for key, pairs in groups.items():
            settings = {
                (row.batch_size, row.sequence_length, row.throughput_aggregation)
                for row, _ in pairs
            }
            if len(settings) != 1:
                raise ValueError(
                    "Inference cohort shapes or throughput settings differ"
                )
            memory = [base.memory_bytes / row.memory_bytes for row, base in pairs]
            size = [base.model_size / row.model_size for row, base in pairs]
            tps = [
                row.tokens_per_second / base.tokens_per_second for row, base in pairs
            ]
            macs = [base.macs_per_call / row.macs_per_call for row, base in pairs]
            efficiency = (
                tps if params.efficiency_measure == "tokens_per_second" else macs
            )
            components = [memory, size, efficiency]
            score = (
                hypot(*(fmean(values) for values in components)) / sqrt(len(components))
                if params.cohort_aggregation == "mean_ratios_then_rms"
                else hypot(*(value for values in components for value in values))
                / sqrt(len(components) * len(pairs))
            )
            first = pairs[0][0]
            expected_count = len(params.datasets) * (
                1 if key.model is not None else len(params.models)
            )
            results.append(
                InferenceScoreResult(
                    memory_measure=params.memory_measure,
                    score_name="slmq_infer_cpu_proxy"
                    if params.memory_measure == "max_end_process_rss_proxy"
                    else "slmq_infer",
                    **key._asdict(),
                    baseline_variant=params.baseline_variant,
                    batch_size=first.batch_size,
                    sequence_length=first.sequence_length,
                    throughput_aggregation=first.throughput_aggregation,
                    aggregation_scope=params.aggregation_scope,
                    cohort_aggregation=params.cohort_aggregation,
                    efficiency_measure=params.efficiency_measure,
                    model_size_measure=params.model_size_measure,
                    paired_count=len(pairs),
                    expected_paired_count=expected_count,
                    complete_cohort=len(pairs) == expected_count,
                    all_inputs_complete=all(
                        row.complete_run and base.complete_run for row, base in pairs
                    ),
                    mean_memory_ratio=fmean(memory),
                    mean_size_ratio=fmean(size),
                    mean_tps_ratio=fmean(tps),
                    mean_inverse_macs_ratio=fmean(macs),
                    mean_efficiency_ratio=fmean(efficiency),
                    score=score,
                    scaled_score=score * params.score_scale,
                )
            )
        return results

    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        if not isinstance(input_data, InferenceScoreInput):
            raise TypeError("InferenceScoreBenchmark requires InferenceScoreInput")
        for result in self.calculate(input_data):
            yield result.model_dump()
