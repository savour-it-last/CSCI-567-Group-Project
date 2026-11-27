from collections.abc import Generator, Iterable
from pathlib import Path
from typing import Literal, Protocol, cast

from pydantic import BaseModel, NonNegativeInt, PositiveInt

from base import BaseModelRunner, TokenUsage
from src.benchmarks.perplexity import PerplexityInputColumns, PerplexityRecord
from src.experiments.text import TextInputConfig
from src.model_runners.likelihood import (
    LikelihoodOutput,
    TokenLikelihoodInput,
    TokenScoringSettings,
)
from src.models.base import BaseEntryExperiment, LoadedTokenizer, ModelBundle
from src.models.benchmark import RunIdentity
from src.observers.environment import ObservationSettings


class PerplexityExecutionConfig(BaseModel):
    variant: str
    protocol_id: str
    output_file: Path
    skip_completed_calls: bool
    record_limit: PositiveInt | None = None
    window_tokens: PositiveInt
    remainder: Literal["drop", "include"]
    text_separator: str
    add_special_tokens: bool
    scoring: TokenScoringSettings
    observer: ObservationSettings
    output_columns: PerplexityInputColumns


class PerplexityConfig(TextInputConfig):
    execution: PerplexityExecutionConfig | None = None


class PerplexityWindowEntry(RunIdentity):
    call_id: str
    entry_id: str
    run_signature: str
    token_start: NonNegativeInt
    token_end: PositiveInt
    corpus_tokens: PositiveInt
    token_ids: list[NonNegativeInt]


class PerplexityCallResult(PerplexityRecord):
    run_signature: str
    token_start: NonNegativeInt
    token_end: PositiveInt
    corpus_tokens: PositiveInt
    input_tokens: PositiveInt
    context_tokens: PositiveInt
    truncated_context_tokens: NonNegativeInt


class _CorpusTokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


class PerplexityEntryBuilder:
    @staticmethod
    def tokenize(
        texts: Iterable[str],
        tokenizer: LoadedTokenizer,
        settings: PerplexityExecutionConfig,
    ) -> list[int]:
        # Join BEFORE tokenizing: independent row encoding can change boundaries.
        corpus = settings.text_separator.join(texts)
        return cast(_CorpusTokenizer, tokenizer).encode(
            corpus, add_special_tokens=settings.add_special_tokens
        )

    @staticmethod
    def windows(
        tokens: list[int],
        identity: RunIdentity,
        settings: PerplexityExecutionConfig,
        signature: str,
    ) -> Generator[PerplexityWindowEntry, None, None]:
        if settings.window_tokens < 2:
            raise ValueError("Perplexity windows need at least two tokens")
        if settings.scoring.max_input_tokens < settings.window_tokens - 1:
            raise ValueError("Scoring input cap is smaller than the perplexity window")
        for start in range(0, len(tokens), settings.window_tokens):
            end = min(start + settings.window_tokens, len(tokens))
            if end - start < settings.window_tokens and settings.remainder == "drop":
                return
            if end - start < 2:
                return  # A singleton cannot provide a next-token target.
            identifier = f"tokens:{start}:{end}"
            yield PerplexityWindowEntry(
                **identity.model_dump(),
                call_id=identifier,
                entry_id=identifier,
                run_signature=signature,
                token_start=start,
                token_end=end,
                corpus_tokens=len(tokens),
                token_ids=tokens[start:end],
            )


class PerplexityExperiment(
    BaseEntryExperiment[PerplexityWindowEntry, PerplexityCallResult]
):
    def __init__(self, settings: TokenScoringSettings) -> None:
        self.settings = settings

    def execute(
        self,
        model: ModelBundle,
        model_runner: BaseModelRunner,
        entry: PerplexityWindowEntry,
    ) -> PerplexityCallResult:
        if len(entry.token_ids) < 2 or entry.token_end - entry.token_start != len(
            entry.token_ids
        ):
            raise ValueError("Perplexity entry must contain its complete token window")
        output = model_runner.run(
            model,
            TokenLikelihoodInput(
                context_tokens=entry.token_ids[:1],
                continuation_tokens=entry.token_ids[1:],
                settings=self.settings,
            ),
            TokenUsage(),
        )
        if not isinstance(output, LikelihoodOutput):
            raise TypeError("PerplexityExperiment requires a likelihood-scoring runner")
        if (
            output.truncated_context_tokens
            or output.scored_tokens != len(entry.token_ids) - 1
        ):
            raise ValueError(
                "Perplexity must score every next-token target without truncation"
            )
        return PerplexityCallResult(
            **entry.model_dump(exclude={"token_ids"}),
            negative_log_likelihood_sum=-output.log_probability_sum,
            scored_tokens=output.scored_tokens,
            input_tokens=output.input_tokens,
            context_tokens=output.context_tokens,
            truncated_context_tokens=output.truncated_context_tokens,
        )
