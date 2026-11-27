from collections.abc import Generator
from math import exp, fsum
from pathlib import Path
from statistics import fmean
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, FiniteFloat, PositiveInt

from base import BaseBenchmark
from src.models.benchmark import RunIdentity, RunKey


class PerplexityRecord(RunIdentity):
    """One saved scoring call for a text window, with loss summed over targets."""

    call_id: Annotated[str, Field(min_length=1)]
    entry_id: Annotated[str, Field(min_length=1)]
    negative_log_likelihood_sum: Annotated[FiniteFloat, Field(ge=0)]
    scored_tokens: PositiveInt


class PerplexityInputColumns(BaseModel):
    # Each value is a physical CSV header supplied by YAML.
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str
    call_id: str
    entry_id: str
    negative_log_likelihood_sum: str
    scored_tokens: str


class PerplexityParameters(BaseModel):
    # The producer must use this logarithm base when saving NLL values.
    log_base: Literal["e", "2"]
    aggregation: Literal["token_weighted", "mean_window"]


class PerplexityBenchmarkConfig(BaseModel):
    input_files: list[Path]
    output_file: Path
    columns: PerplexityInputColumns
    params: PerplexityParameters


class PerplexityInput(BaseModel):
    config: PerplexityBenchmarkConfig
    records: list[PerplexityRecord]


class PerplexityResult(RunIdentity):
    log_base: str
    aggregation: str
    windows: PositiveInt
    scored_tokens: PositiveInt
    negative_log_likelihood_sum: Annotated[FiniteFloat, Field(ge=0)]
    mean_negative_log_likelihood: Annotated[FiniteFloat, Field(ge=0)]
    perplexity: Annotated[FiniteFloat, Field(ge=1)]


class PerplexityBenchmark(BaseBenchmark):
    """Calculate from saved sufficient statistics; no model work or file I/O."""

    def calculate(self, data: PerplexityInput) -> list[PerplexityResult]:
        if not data.records:
            raise ValueError("Perplexity requires saved scoring records")
        groups: dict[RunKey, list[PerplexityRecord]] = {}
        calls: set[tuple[RunKey, str]] = set()
        entries: set[tuple[RunKey, str]] = set()
        for record in data.records:
            call = (record.key(), record.call_id)
            entry = (record.key(), record.entry_id)
            if call in calls:
                raise ValueError(f"Duplicate call ID: {record.call_id}")
            if entry in entries:
                raise ValueError(f"Duplicate text window: {record.entry_id}")
            calls.add(call)
            entries.add(entry)
            groups.setdefault(record.key(), []).append(record)

        params = data.config.params
        results: list[PerplexityResult] = []
        for key, records in groups.items():
            total_loss = fsum(row.negative_log_likelihood_sum for row in records)
            tokens = sum(row.scored_tokens for row in records)
            mean_loss = (
                fmean(
                    row.negative_log_likelihood_sum / row.scored_tokens
                    for row in records
                )
                if params.aggregation == "mean_window"
                else total_loss / tokens
            )
            # Exponentiation follows the configured NLL units. Overflow raises.
            perplexity = exp(mean_loss) if params.log_base == "e" else 2.0**mean_loss
            results.append(
                PerplexityResult(
                    **key._asdict(),
                    log_base=params.log_base,
                    aggregation=params.aggregation,
                    windows=len(records),
                    scored_tokens=tokens,
                    negative_log_likelihood_sum=total_loss,
                    mean_negative_log_likelihood=mean_loss,
                    perplexity=perplexity,
                )
            )
        return results

    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        if not isinstance(input_data, PerplexityInput):
            raise TypeError("PerplexityBenchmark requires PerplexityInput")
        for result in self.calculate(input_data):
            yield result.model_dump()
