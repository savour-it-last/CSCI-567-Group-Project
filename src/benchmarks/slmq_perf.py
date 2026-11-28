from collections.abc import Generator
from math import hypot, sqrt
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, Field, FiniteFloat, PositiveInt

from base import BaseBenchmark
from src.models.benchmark import RunIdentity


class PerformanceRecord(RunIdentity):
    """One saved accuracy summary; accuracy is a fraction, not a percentage."""

    scoring_rule: Annotated[str, Field(min_length=1)]
    accuracy_aggregation: Annotated[str, Field(min_length=1)]
    questions: PositiveInt
    accuracy: Annotated[FiniteFloat, Field(ge=0, le=1)]


class PerformanceInputColumns(BaseModel):
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    scoring_rule: str
    accuracy_aggregation: str
    questions: str
    accuracy: str


class PerformancePerplexityRecord(RunIdentity):
    windows: PositiveInt
    scored_tokens: PositiveInt
    log_base: Annotated[str, Field(min_length=1)]
    aggregation: Annotated[str, Field(min_length=1)]
    perplexity: Annotated[FiniteFloat, Field(ge=1)]


class PerformancePerplexityColumns(BaseModel):
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    windows: str
    scored_tokens: str
    log_base: str
    aggregation: str
    perplexity: str


class PerformancePerplexitySource(BaseModel):
    ratio_direction: Literal["baseline_over_variant", "variant_over_baseline"]
    input_files: list[Path]
    columns: PerformancePerplexityColumns
    dataset: str
    split: str


class PerformanceParameters(BaseModel):
    baseline_variant: Annotated[str, Field(min_length=1)]
    # Dataset -> expected split. Each configured dataset has equal weight.
    datasets: Annotated[dict[str, str], Field(min_length=1)]
    require_complete_suite: bool
    dataset_aggregation: Literal["root_mean_square", "arithmetic_mean"]
    score_scale: Annotated[FiniteFloat, Field(gt=0)]
    zero_baseline: Literal["error", "record_null"] = "error"


class PerformanceBenchmarkConfig(BaseModel):
    input_files: list[Path]
    output_file: Path
    columns: PerformanceInputColumns
    params: PerformanceParameters
    perplexity: PerformancePerplexitySource | None


class PerformanceInput(BaseModel):
    config: PerformanceBenchmarkConfig
    records: list[PerformanceRecord]
    perplexity_records: list[PerformancePerplexityRecord]


class PerformanceKey(NamedTuple):
    model: str
    variant: str
    protocol_id: str
    scoring_rule: str
    accuracy_aggregation: str


class PerformanceResult(BaseModel):
    model: str
    variant: str
    baseline_variant: str
    protocol_id: str
    scoring_rule: str
    accuracy_aggregation: str
    dataset_aggregation: str
    dataset_count: PositiveInt
    expected_dataset_count: PositiveInt
    complete_suite: bool
    includes_perplexity: bool
    perplexity_log_base: str | None
    perplexity_aggregation: str | None
    perplexity_ratio_direction: str | None
    mean_retention: Annotated[FiniteFloat, Field(ge=0)] | None
    rms_retention: Annotated[FiniteFloat, Field(ge=0)] | None
    score: Annotated[FiniteFloat, Field(ge=0)] | None
    scaled_score: Annotated[FiniteFloat, Field(ge=0)] | None

    score_status: Literal["defined", "undefined_zero_baseline"] = "defined"
    undefined_datasets: str | None = None


class PerformanceBenchmark(BaseBenchmark):
    """Calculate SLMQ_perf from saved quality summaries, without file/model I/O."""

    @staticmethod
    def _groups(
        data: PerformanceInput,
    ) -> dict[PerformanceKey, dict[str, PerformanceRecord]]:
        if not data.records:
            raise ValueError("SLMQ_perf requires saved accuracy summaries")
        params = data.config.params
        groups: dict[PerformanceKey, dict[str, PerformanceRecord]] = {}
        for row in data.records:
            if row.dataset not in params.datasets:
                raise ValueError(f"Unconfigured accuracy dataset: {row.dataset}")
            if row.split != params.datasets[row.dataset]:
                raise ValueError(f"Unexpected split for dataset: {row.dataset}")
            key = PerformanceKey(
                row.model,
                row.variant,
                row.protocol_id,
                row.scoring_rule,
                row.accuracy_aggregation,
            )
            entries = groups.setdefault(key, {})
            if row.dataset in entries:
                raise ValueError(f"Duplicate accuracy summary: {key}/{row.dataset}")
            entries[row.dataset] = row
        if params.require_complete_suite:
            for key, entries in groups.items():
                if set(entries) != set(params.datasets):
                    raise ValueError(f"Incomplete dataset suite: {key}")
        return groups

    @staticmethod
    def _perplexity_groups(
        data: PerformanceInput,
    ) -> dict[tuple[str, str, str], PerformancePerplexityRecord]:
        source = data.config.perplexity
        if source is None:
            if data.perplexity_records:
                raise ValueError("Perplexity records require a configured source")
            return {}
        if not data.perplexity_records:
            raise ValueError("Configured perplexity source requires saved summaries")
        groups: dict[tuple[str, str, str], PerformancePerplexityRecord] = {}
        for row in data.perplexity_records:
            if row.dataset != source.dataset or row.split != source.split:
                raise ValueError("Unexpected perplexity dataset or split")
            key = (row.model, row.variant, row.protocol_id)
            if key in groups:
                raise ValueError(f"Duplicate perplexity summary: {key}")
            groups[key] = row
        return groups

    def calculate(self, data: PerformanceInput) -> list[PerformanceResult]:
        params = data.config.params
        groups = self._groups(data)
        perplexities = self._perplexity_groups(data)
        results: list[PerformanceResult] = []
        for key, entries in groups.items():
            if key.variant == params.baseline_variant:
                continue
            baseline_key = key._replace(variant=params.baseline_variant)
            if baseline_key not in groups:
                raise ValueError(f"Missing matching baseline: {baseline_key}")
            baseline = groups[baseline_key]
            ratios: list[float] = []
            undefined: list[str] = []
            for dataset, row in entries.items():
                if dataset not in baseline:
                    raise ValueError(f"Missing baseline dataset: {dataset}")
                reference = baseline[dataset]
                if row.questions != reference.questions:
                    raise ValueError(f"Baseline question counts differ: {dataset}")
                if reference.accuracy == 0:
                    if params.zero_baseline == "record_null":
                        undefined.append(dataset)
                        continue
                    raise ValueError(
                        f"Retention is undefined for zero baseline: {dataset}"
                    )
                ratios.append(row.accuracy / reference.accuracy)
            ppl: PerformancePerplexityRecord | None = None
            if data.config.perplexity is not None:
                ppl_key = (key.model, key.variant, key.protocol_id)
                base_ppl_key = (key.model, params.baseline_variant, key.protocol_id)
                if ppl_key not in perplexities or base_ppl_key not in perplexities:
                    raise ValueError(f"Missing matching perplexity pair: {ppl_key}")
                ppl = perplexities[ppl_key]
                base_ppl = perplexities[base_ppl_key]
                if (
                    ppl.windows != base_ppl.windows
                    or ppl.scored_tokens != base_ppl.scored_tokens
                    or ppl.log_base != base_ppl.log_base
                    or ppl.aggregation != base_ppl.aggregation
                ):
                    raise ValueError(
                        "Perplexity baseline counts and settings must match"
                    )
                # YAML makes the inferred inverse-PPL interpretation explicit.
                ratios.append(
                    base_ppl.perplexity / ppl.perplexity
                    if data.config.perplexity.ratio_direction == "baseline_over_variant"
                    else ppl.perplexity / base_ppl.perplexity
                )
            mean_ratio = fmean(ratios) if not undefined else None
            # Equivalent to sqrt(mean(ratio**2)), without squaring overflow.
            rms_ratio = hypot(*ratios) / sqrt(len(ratios)) if not undefined else None
            score = (
                rms_ratio
                if params.dataset_aggregation == "root_mean_square"
                else mean_ratio
            )
            results.append(
                PerformanceResult(
                    **key._asdict(),
                    baseline_variant=params.baseline_variant,
                    dataset_aggregation=params.dataset_aggregation,
                    dataset_count=len(entries) + int(ppl is not None),
                    expected_dataset_count=len(params.datasets) + int(ppl is not None),
                    complete_suite=set(entries) == set(params.datasets),
                    includes_perplexity=ppl is not None,
                    perplexity_log_base=ppl.log_base if ppl is not None else None,
                    perplexity_aggregation=ppl.aggregation if ppl is not None else None,
                    perplexity_ratio_direction=(
                        data.config.perplexity.ratio_direction
                        if data.config.perplexity is not None
                        else None
                    ),
                    mean_retention=mean_ratio,
                    rms_retention=rms_ratio,
                    score=score,
                    scaled_score=score * params.score_scale
                    if score is not None
                    else None,
                    score_status="undefined_zero_baseline" if undefined else "defined",
                    undefined_datasets=";".join(undefined) if undefined else None,
                )
            )
        if not results:
            raise ValueError("SLMQ_perf requires at least one nonbaseline variant")
        return results

    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        if not isinstance(input_data, PerformanceInput):
            raise TypeError("PerformanceBenchmark requires PerformanceInput")
        for result in self.calculate(input_data):
            yield result.model_dump()
