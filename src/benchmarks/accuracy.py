from collections import defaultdict
from collections.abc import Generator
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt

from base import BaseBenchmark
from src.models.benchmark import RunIdentity, RunKey

ScoringRule = Literal["sum", "per_token", "per_character"]


class AccuracyRecord(RunIdentity):
    """One saved choice-scoring call, whether produced by an LLM or a fixture."""

    call_id: Annotated[str, Field(min_length=1)]
    entry_id: Annotated[str, Field(min_length=1)]
    category: Annotated[str, Field(min_length=1)]
    choice_index: NonNegativeInt
    choice_count: PositiveInt
    reference_choice: NonNegativeInt
    log_probability_sum: Annotated[FiniteFloat, Field(le=0)]
    scored_tokens: PositiveInt
    choice_characters: PositiveInt


class AccuracyInputColumns(BaseModel):
    # Logical roles stay stable; every physical CSV header comes from YAML.
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    call_id: str
    entry_id: str
    category: str
    choice_index: str
    choice_count: str
    reference_choice: str
    log_probability_sum: str
    scored_tokens: str
    choice_characters: str


class AccuracyParameters(BaseModel):
    scoring_rules: list[ScoringRule]
    tie_break: Literal["first", "last", "error"]
    aggregation: Literal["micro", "macro"]
    score_scale: Annotated[FiniteFloat, Field(gt=0)]
    baseline_variant: str | None
    zero_baseline: Literal["error", "record_null"] = "error"


class AccuracyBenchmarkConfig(BaseModel):
    input_files: list[Path]
    output_file: Path
    columns: AccuracyInputColumns
    params: AccuracyParameters


class AccuracyInput(BaseModel):
    config: AccuracyBenchmarkConfig
    records: list[AccuracyRecord]


class AccuracyResult(RunIdentity):
    scoring_rule: ScoringRule
    aggregation: str
    questions: int
    correct: int
    accuracy: Annotated[FiniteFloat, Field(ge=0, le=1)]
    scaled_accuracy: FiniteFloat
    accuracy_retention: FiniteFloat | None
    scaled_accuracy_retention: FiniteFloat | None
    retention_status: Literal[
        "not_requested", "reference", "defined", "undefined_zero_baseline"
    ] = "not_requested"


class AccuracyBenchmark(BaseBenchmark):
    """Calculate accuracy from saved scores. Never load models or open files."""

    @staticmethod
    def _score(record: AccuracyRecord, rule: ScoringRule) -> float:
        if rule == "per_token":
            return record.log_probability_sum / record.scored_tokens
        if rule == "per_character":
            return record.log_probability_sum / record.choice_characters
        return record.log_probability_sum

    @classmethod
    def _prediction(
        cls, choices: list[AccuracyRecord], rule: ScoringRule, tie_break: str
    ) -> int:
        scores = [cls._score(record, rule) for record in choices]
        highest = max(scores)
        winners = [
            record.choice_index
            for record, score in zip(choices, scores, strict=True)
            if score == highest
        ]
        if len(winners) > 1 and tie_break == "error":
            raise ValueError(f"Tied choice scores for entry {choices[0].entry_id}")
        return max(winners) if tie_break == "last" else min(winners)

    @staticmethod
    def _groups(
        records: list[AccuracyRecord],
    ) -> dict[RunKey, dict[str, list[AccuracyRecord]]]:
        groups: dict[RunKey, dict[str, list[AccuracyRecord]]] = {}
        seen: set[tuple[RunKey, str]] = set()
        for record in records:
            call = (record.key(), record.call_id)
            if call in seen:
                raise ValueError(f"Duplicate call ID: {record.call_id}")
            seen.add(call)
            if record.choice_index >= record.choice_count:
                raise ValueError(
                    f"Choice index outside choice_count: {record.entry_id}"
                )
            if record.reference_choice >= record.choice_count:
                raise ValueError(f"Reference outside choice_count: {record.entry_id}")
            groups.setdefault(record.key(), {}).setdefault(record.entry_id, []).append(
                record
            )
        for entries in groups.values():
            for entry_id, choices in entries.items():
                first = choices[0]
                if sorted(record.choice_index for record in choices) != list(
                    range(first.choice_count)
                ):
                    raise ValueError(f"Incomplete or duplicate choices: {entry_id}")
                if any(
                    record.reference_choice != first.reference_choice
                    or record.choice_count != first.choice_count
                    or record.category != first.category
                    for record in choices
                ):
                    raise ValueError(f"Inconsistent question metadata: {entry_id}")
        return groups

    @staticmethod
    def _cohort(
        entries: dict[str, list[AccuracyRecord]],
    ) -> dict[str, tuple[int, int, str]]:
        return {
            entry_id: (
                choices[0].reference_choice,
                choices[0].choice_count,
                choices[0].category,
            )
            for entry_id, choices in entries.items()
        }

    def calculate(self, data: AccuracyInput) -> list[AccuracyResult]:
        config = data.config.params
        if not config.scoring_rules or len(set(config.scoring_rules)) != len(
            config.scoring_rules
        ):
            raise ValueError("scoring_rules must be nonempty and unique")
        if not data.records:
            raise ValueError("Accuracy requires saved choice records")

        groups = self._groups(data.records)
        results: dict[tuple[RunKey, ScoringRule], AccuracyResult] = {}
        for key, entries in groups.items():
            if config.baseline_variant is not None:
                baseline = key._replace(variant=config.baseline_variant)
                if baseline not in groups:
                    raise ValueError(f"Missing matching baseline: {baseline}")
                if self._cohort(entries) != self._cohort(groups[baseline]):
                    raise ValueError("Baseline and variant question sets must match")
            for rule in config.scoring_rules:
                outcomes: list[bool] = []
                categories: dict[str, list[bool]] = defaultdict(list)
                for choices in entries.values():
                    correct = self._prediction(choices, rule, config.tie_break) == (
                        choices[0].reference_choice
                    )
                    outcomes.append(correct)
                    categories[choices[0].category].append(correct)
                accuracy = (
                    fmean(fmean(values) for values in categories.values())
                    if config.aggregation == "macro"
                    else fmean(outcomes)
                )
                results[(key, rule)] = AccuracyResult(
                    **key._asdict(),
                    scoring_rule=rule,
                    aggregation=config.aggregation,
                    questions=len(outcomes),
                    correct=sum(outcomes),
                    accuracy=accuracy,
                    scaled_accuracy=accuracy * config.score_scale,
                    accuracy_retention=None,
                    scaled_accuracy_retention=None,
                )

        if config.baseline_variant is not None:
            for (key, rule), result in results.items():
                if key.variant == config.baseline_variant:
                    results[(key, rule)] = result.model_copy(
                        update={"retention_status": "reference"}
                    )
                    continue
                baseline_key = key._replace(variant=config.baseline_variant)
                baseline_accuracy = results[(baseline_key, rule)].accuracy
                if baseline_accuracy == 0:
                    if config.zero_baseline == "record_null":
                        results[(key, rule)] = result.model_copy(
                            update={"retention_status": "undefined_zero_baseline"}
                        )
                        continue
                    raise ValueError(
                        "Accuracy retention is undefined for a zero baseline"
                    )
                retention = result.accuracy / baseline_accuracy
                results[(key, rule)] = AccuracyResult.model_validate(
                    {
                        **result.model_dump(),
                        "retention_status": "defined",
                        "accuracy_retention": retention,
                        "scaled_accuracy_retention": retention * config.score_scale,
                    }
                )
        return list(results.values())

    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        # Adapt typed records to the existing BaseBenchmark generator contract.
        if not isinstance(input_data, AccuracyInput):
            raise TypeError("AccuracyBenchmark requires AccuracyInput")
        for result in self.calculate(input_data):
            yield result.model_dump()
