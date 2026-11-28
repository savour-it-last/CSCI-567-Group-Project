from collections.abc import Generator
from math import hypot, sqrt
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import AliasChoices, BaseModel, Field, FiniteFloat, PositiveInt

from base import BaseBenchmark
from src.models.benchmark import RunIdentity, RunKey


class QuantizationScoreRecord(RunIdentity):
    repetitions: PositiveInt
    complete_run: bool
    time_aggregation: Annotated[str, Field(min_length=1)]
    quantization_seconds: Annotated[FiniteFloat, Field(gt=0)]
    memory_bytes: Annotated[
        FiniteFloat,
        Field(
            gt=0, validation_alias=AliasChoices("memory_bytes", "peak_gpu_memory_bytes")
        ),
    ]


class QuantizationScoreColumns(BaseModel):
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    repetitions: str
    complete_run: str
    time_aggregation: str
    quantization_seconds: str
    memory_bytes: str = Field(
        validation_alias=AliasChoices("memory_bytes", "peak_gpu_memory_bytes")
    )


class QuantizationScoreParameters(BaseModel):
    memory_measure: Literal["cuda_allocator_peak", "max_end_process_rss_proxy"] = (
        "cuda_allocator_peak"
    )
    models: Annotated[list[str], Field(min_length=1)]
    datasets: Annotated[dict[str, str], Field(min_length=1)]
    variants: Annotated[list[str], Field(min_length=1)]
    require_complete_cohort: bool
    require_complete_inputs: bool
    normalization_scope: Literal["per_model_dataset", "global"]
    aggregation_scope: Literal["per_model", "all_models"]
    cohort_aggregation: Literal["mean_ratios_then_rms", "rms_all_ratios"]
    score_scale: Annotated[FiniteFloat, Field(gt=0)]


class QuantizationScoreConfig(BaseModel):
    input_files: list[Path]
    output_file: Path
    columns: QuantizationScoreColumns
    params: QuantizationScoreParameters


class QuantizationScoreInput(BaseModel):
    config: QuantizationScoreConfig
    records: list[QuantizationScoreRecord]


class QuantizationScoreKey(NamedTuple):
    model: str | None
    variant: str
    protocol_id: str


class QuantizationScoreResult(BaseModel):
    memory_measure: Literal["cuda_allocator_peak", "max_end_process_rss_proxy"]
    score_name: Literal["slmq_quant", "slmq_quant_cpu_proxy"]
    model: str | None
    variant: str
    protocol_id: str
    time_aggregation: str
    repetitions: PositiveInt
    normalization_scope: str
    aggregation_scope: str
    cohort_aggregation: str
    paired_count: PositiveInt
    expected_paired_count: PositiveInt
    expected_variant_count: PositiveInt
    min_reference_variant_count: PositiveInt
    max_reference_variant_count: PositiveInt
    complete_cohort: bool
    all_inputs_complete: bool
    min_reference_seconds: Annotated[FiniteFloat, Field(gt=0)]
    max_reference_seconds: Annotated[FiniteFloat, Field(gt=0)]
    min_reference_memory_bytes: Annotated[FiniteFloat, Field(gt=0)]
    max_reference_memory_bytes: Annotated[FiniteFloat, Field(gt=0)]
    mean_time_ratio: Annotated[FiniteFloat, Field(gt=0)]
    mean_memory_ratio: Annotated[FiniteFloat, Field(gt=0)]
    score: Annotated[FiniteFloat, Field(gt=0)]
    scaled_score: Annotated[FiniteFloat, Field(gt=0)]


class QuantizationScoreBenchmark(BaseBenchmark):
    """Calculate SLMQ_quant from saved cost summaries; no GPU/model work or I/O."""

    @staticmethod
    def _normalization_key(row: QuantizationScoreRecord, scope: str) -> tuple[str, ...]:
        if scope == "global":
            return (row.protocol_id,)
        return (row.protocol_id, row.model, row.dataset, row.split)

    def calculate(self, data: QuantizationScoreInput) -> list[QuantizationScoreResult]:
        if not data.records:
            raise ValueError("SLMQ_quant requires saved quantization cost summaries")
        params = data.config.params
        if len(params.models) != len(set(params.models)) or len(params.variants) != len(
            set(params.variants)
        ):
            raise ValueError("Configured models and variants must be unique")
        seen: set[RunKey] = set()
        cohorts: dict[str, set[tuple[str, str, str]]] = {}
        pools: dict[tuple[str, ...], list[QuantizationScoreRecord]] = {}
        groups: dict[QuantizationScoreKey, list[QuantizationScoreRecord]] = {}
        for row in data.records:
            if (
                row.model not in params.models
                or row.variant not in params.variants
                or row.dataset not in params.datasets
            ):
                raise ValueError("Unconfigured quantization model, variant, or dataset")
            if row.split != params.datasets[row.dataset]:
                raise ValueError(f"Unexpected calibration split: {row.dataset}")
            if params.require_complete_inputs and not row.complete_run:
                raise ValueError("Incomplete quantization input")
            if row.key() in seen:
                raise ValueError(f"Duplicate quantization summary: {row.key()}")
            seen.add(row.key())
            cohorts.setdefault(row.protocol_id, set()).add(
                (row.model, row.dataset, row.variant)
            )
            pools.setdefault(
                self._normalization_key(row, params.normalization_scope), []
            ).append(row)
            model = row.model if params.aggregation_scope == "per_model" else None
            groups.setdefault(
                QuantizationScoreKey(model, row.variant, row.protocol_id), []
            ).append(row)
        expected = {
            (model, dataset, variant)
            for model in params.models
            for dataset in params.datasets
            for variant in params.variants
        }
        complete = {
            protocol: cohort == expected for protocol, cohort in cohorts.items()
        }
        if params.require_complete_cohort and not all(complete.values()):
            raise ValueError("Incomplete quantization comparison cohort")
        references: dict[tuple[str, ...], tuple[float, float]] = {}
        reference_counts: dict[tuple[str, ...], int] = {}
        for pool_key, rows in pools.items():
            reference_counts[pool_key] = len({row.variant for row in rows})
            if len({(row.repetitions, row.time_aggregation) for row in rows}) != 1:
                raise ValueError(
                    "Normalization pool repetition counts or aggregation differ"
                )
            references[pool_key] = (
                max(row.quantization_seconds for row in rows),
                max(row.memory_bytes for row in rows),
            )
        inputs_complete = {
            protocol: all(
                row.complete_run for row in data.records if row.protocol_id == protocol
            )
            for protocol in cohorts
        }

        results: list[QuantizationScoreResult] = []
        for group_key, rows in groups.items():
            if len({(row.repetitions, row.time_aggregation) for row in rows}) != 1:
                raise ValueError(
                    "Quantization cohort repetition counts or aggregation differ"
                )
            reference_values = [
                references[self._normalization_key(row, params.normalization_scope)]
                for row in rows
            ]
            observed_counts = [
                reference_counts[
                    self._normalization_key(row, params.normalization_scope)
                ]
                for row in rows
            ]
            time_ratios = [
                reference[0] / row.quantization_seconds
                for reference, row in zip(reference_values, rows, strict=True)
            ]
            memory_ratios = [
                reference[1] / row.memory_bytes
                for reference, row in zip(reference_values, rows, strict=True)
            ]
            components = [time_ratios, memory_ratios]
            score = (
                hypot(*(fmean(values) for values in components)) / sqrt(len(components))
                if params.cohort_aggregation == "mean_ratios_then_rms"
                else hypot(*(value for values in components for value in values))
                / sqrt(len(components) * len(rows))
            )
            results.append(
                QuantizationScoreResult(
                    memory_measure=params.memory_measure,
                    score_name="slmq_quant_cpu_proxy"
                    if params.memory_measure == "max_end_process_rss_proxy"
                    else "slmq_quant",
                    **group_key._asdict(),
                    time_aggregation=rows[0].time_aggregation,
                    repetitions=rows[0].repetitions,
                    normalization_scope=params.normalization_scope,
                    aggregation_scope=params.aggregation_scope,
                    cohort_aggregation=params.cohort_aggregation,
                    paired_count=len(rows),
                    expected_paired_count=len(params.datasets)
                    * (1 if group_key.model is not None else len(params.models)),
                    expected_variant_count=len(params.variants),
                    min_reference_variant_count=min(observed_counts),
                    max_reference_variant_count=max(observed_counts),
                    complete_cohort=complete[group_key.protocol_id],
                    all_inputs_complete=inputs_complete[group_key.protocol_id],
                    min_reference_seconds=min(value[0] for value in reference_values),
                    max_reference_seconds=max(value[0] for value in reference_values),
                    min_reference_memory_bytes=min(
                        value[1] for value in reference_values
                    ),
                    max_reference_memory_bytes=max(
                        value[1] for value in reference_values
                    ),
                    mean_time_ratio=fmean(time_ratios),
                    mean_memory_ratio=fmean(memory_ratios),
                    score=score,
                    scaled_score=score * params.score_scale,
                )
            )
        return results

    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        if not isinstance(input_data, QuantizationScoreInput):
            raise TypeError(
                "QuantizationScoreBenchmark requires QuantizationScoreInput"
            )
        for result in self.calculate(input_data):
            yield result.model_dump()
