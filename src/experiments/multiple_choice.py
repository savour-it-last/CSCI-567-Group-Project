import re
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, NonNegativeInt, PositiveInt

from base import BaseModelRunner, TokenUsage
from src.benchmarks.accuracy import AccuracyInputColumns, AccuracyRecord
from src.model_runners.likelihood import (
    LikelihoodInput,
    LikelihoodOutput,
    LikelihoodSettings,
)
from src.models.base import BaseEntryExperiment, ModelBundle
from src.models.benchmark import RunIdentity
from src.observers.environment import ObservationSettings
from src.utils import RowUtils


class AccuracyColumns(BaseModel):
    question: str
    choices: list[str]
    answer: str
    choice_labels: str | None
    entry_id: str | None = None
    category: str | None = None
    context_end: str | None = None
    activity: str | None = None


class AccuracyPromptConfig(BaseModel):
    template: str
    choice_template: str
    choice_separator: str
    display_labels: list[str] | None


class AccuracyInputConfig(BaseModel):
    split: str
    columns: AccuracyColumns
    prompt: AccuracyPromptConfig | None = None
    preprocessing: Literal["none", "hellaswag"] = "none"


class AccuracyExecutionConfig(BaseModel):
    dataset: str
    variant: str
    protocol_id: str
    output_file: Path
    skip_completed_calls: bool
    record_limit: PositiveInt | None = None
    prompt_template: str
    context_prefix: str
    continuation_prefix: str
    strip_choices: bool
    default_category: str
    scoring: LikelihoodSettings
    observer: ObservationSettings
    output_columns: AccuracyInputColumns


class AccuracyConfig(BaseModel):
    datasets: dict[str, AccuracyInputConfig]
    execution: AccuracyExecutionConfig | None = None


class ParsedQuestion(BaseModel):
    question: str
    choices: list[str]
    reference_choice: NonNegativeInt


class AccuracyInputValidator:
    @classmethod
    def validate(cls, row: Mapping[str, object], columns: AccuracyColumns) -> None:
        cls.parse(row, columns)

    @staticmethod
    def parse(row: Mapping[str, object], columns: AccuracyColumns) -> ParsedQuestion:
        question = RowUtils.read_column(row, columns.question)
        if not isinstance(question, str) or not question.strip():
            raise ValueError("The configured question must be nonempty text")

        choices: list[str] = []
        for column in columns.choices:
            value = RowUtils.read_column(row, column)
            if isinstance(value, str):
                choices.append(value)
            elif isinstance(value, list):
                for choice in cast(list[object], value):
                    if not isinstance(choice, str):
                        raise ValueError(f"Choices must contain text: {column}")
                    choices.append(choice)
            else:
                raise ValueError(f"Expected text or a list of choices: {column}")

        if not choices or any(not choice.strip() for choice in choices):
            raise ValueError("The configured choices must contain nonempty text")

        answer = RowUtils.read_column(row, columns.answer)
        if isinstance(answer, bool) or not isinstance(answer, (str, int)):
            raise ValueError("The configured answer must be a label or integer index")

        if columns.choice_labels is not None:
            labels = RowUtils.read_column(row, columns.choice_labels)
            if not isinstance(labels, list):
                raise ValueError("Choice labels must be a list")
            typed_labels = cast(list[object], labels)
            if len(typed_labels) != len(choices) or answer not in typed_labels:
                raise ValueError(
                    "Choice labels must match choices and include the answer"
                )
            reference = typed_labels.index(answer)
        else:
            # Some datasets store numeric indices as strings (for example HellaSwag).
            if isinstance(answer, str) and not answer.isdecimal():
                raise ValueError(
                    "Without choice_labels, the answer must be a valid index"
                )
            if int(answer) not in range(len(choices)):
                raise ValueError(
                    "Without choice_labels, the answer must be a valid index"
                )
            reference = int(answer)
        return ParsedQuestion(
            question=question, choices=choices, reference_choice=reference
        )


class HellaSwagPreprocessor:
    """The upstream adapter's fixed data-format cleanup, selected explicitly in YAML."""

    @staticmethod
    def clean(text: str) -> str:
        # Preserve the upstream order, including whitespace left by bracket removal.
        text = text.strip().replace(" [title]", ". ")
        return re.sub(r"\[.*?\]", "", text).replace("  ", " ")

    @classmethod
    def process(
        cls, row: Mapping[str, object], parsed: ParsedQuestion, columns: AccuracyColumns
    ) -> ParsedQuestion:
        if columns.context_end is None or columns.activity is None:
            raise ValueError(
                "HellaSwag requires configured context_end and activity columns"
            )
        ending = RowUtils.read_column(row, columns.context_end)
        activity = RowUtils.read_column(row, columns.activity)
        if not isinstance(ending, str) or not isinstance(activity, str):
            raise ValueError("HellaSwag context ending and activity must be text")
        question = cls.clean(
            activity + ": " + parsed.question + " " + ending.capitalize()
        )
        choices = [cls.clean(choice) for choice in parsed.choices]
        if not question.strip() or any(not choice.strip() for choice in choices):
            raise ValueError("HellaSwag preprocessing left empty context or choices")
        return ParsedQuestion(
            question=question, choices=choices, reference_choice=parsed.reference_choice
        )


class AccuracyChoiceEntry(RunIdentity):
    call_id: str
    entry_id: str
    category: str
    choice_index: NonNegativeInt
    choice_count: PositiveInt
    reference_choice: NonNegativeInt
    choice_text: str
    context: str
    continuation: str
    run_signature: str


class AccuracyCallResult(AccuracyRecord):
    context: str
    continuation: str
    run_signature: str
    input_tokens: PositiveInt
    context_tokens: PositiveInt
    truncated_context_tokens: NonNegativeInt
    is_greedy: bool


class AccuracyQuestionIdentity:
    """Keep full-run question IDs identical when preparing reusable subsets."""

    @staticmethod
    def read(row: Mapping[str, object], ordinal: int, column: str | None) -> str:
        value = RowUtils.read_column(row, column) if column is not None else ordinal
        if (
            isinstance(value, bool)
            or not isinstance(value, (str, int))
            or not str(value)
        ):
            raise ValueError("Configured entry ID must be a nonempty string or integer")
        return str(value)

    @staticmethod
    def unique(
        entry_id: str,
        ordinal: int,
        seen: set[str],
        preprocessing: Literal["none", "hellaswag"],
    ) -> str:
        # HellaSwag ind identifies a source, not a unique question. Preserve
        # legacy first-occurrence IDs and disambiguate repeats by full row order.
        if entry_id in seen and preprocessing == "hellaswag":
            entry_id = f"{entry_id}:row:{ordinal}"
        if entry_id in seen:
            raise ValueError(f"Duplicate source question ID: {entry_id}")
        seen.add(entry_id)
        return entry_id


class AccuracyEntryBuilder:
    @staticmethod
    def choices(
        row: Mapping[str, object],
        ordinal: int,
        identity: RunIdentity,
        columns: AccuracyColumns,
        settings: AccuracyExecutionConfig,
        signature: str,
        prompt: AccuracyPromptConfig | None = None,
        preprocessing: Literal["none", "hellaswag"] = "none",
    ) -> Generator[AccuracyChoiceEntry, None, None]:
        parsed = AccuracyInputValidator.parse(row, columns)
        if preprocessing == "hellaswag":
            parsed = HellaSwagPreprocessor.process(row, parsed, columns)
        entry_id = AccuracyQuestionIdentity.read(row, ordinal, columns.entry_id)
        category = (
            RowUtils.read_column(row, columns.category)
            if columns.category is not None
            else settings.default_category
        )
        if not isinstance(category, str) or not category:
            raise ValueError("Configured category must be nonempty text")
        template = settings.prompt_template
        rendered_choices = "\n".join(parsed.choices)
        if prompt is not None:
            template = prompt.template
            if prompt.display_labels is not None and (
                len(prompt.display_labels) != len(parsed.choices)
                or len(set(prompt.display_labels)) != len(prompt.display_labels)
                or any(not label for label in prompt.display_labels)
            ):
                raise ValueError(
                    "Prompt display labels must uniquely match all choices"
                )
            displayed: list[str] = []
            for index, choice in enumerate(parsed.choices):
                fields: dict[str, object] = {"index": index, "choice": choice}
                if prompt.display_labels is not None:
                    fields["label"] = prompt.display_labels[index]
                displayed.append(prompt.choice_template.format_map(fields))
            rendered_choices = prompt.choice_separator.join(displayed)
        context = settings.context_prefix + template.format(
            question=parsed.question, choices=rendered_choices
        )
        for index, raw_choice in enumerate(parsed.choices):
            choice = raw_choice.strip() if settings.strip_choices else raw_choice
            yield AccuracyChoiceEntry(
                **identity.model_dump(),
                call_id=f"{entry_id}:choice:{index}",
                entry_id=str(entry_id),
                category=category,
                choice_index=index,
                choice_count=len(parsed.choices),
                reference_choice=parsed.reference_choice,
                choice_text=choice,
                context=context,
                continuation=settings.continuation_prefix + choice,
                run_signature=signature,
            )


class AccuracyExperiment(BaseEntryExperiment[AccuracyChoiceEntry, AccuracyCallResult]):
    def __init__(self, settings: LikelihoodSettings) -> None:
        self.settings = settings

    def execute(
        self,
        model: ModelBundle,
        model_runner: BaseModelRunner,
        entry: AccuracyChoiceEntry,
    ) -> AccuracyCallResult:
        if (
            entry.choice_index >= entry.choice_count
            or entry.reference_choice >= entry.choice_count
        ):
            raise ValueError("Choice or reference index exceeds choice_count")
        if not entry.context or not entry.choice_text:
            raise ValueError("Scoring context and choice must be nonempty")
        output = model_runner.run(
            model,
            LikelihoodInput(
                context=entry.context,
                continuation=entry.continuation,
                settings=self.settings,
            ),
            TokenUsage(),
        )
        if not isinstance(output, LikelihoodOutput):
            raise TypeError("AccuracyExperiment requires a likelihood-scoring runner")
        return AccuracyCallResult(
            **entry.model_dump(exclude={"choice_text"}),
            log_probability_sum=output.log_probability_sum,
            scored_tokens=output.scored_tokens,
            choice_characters=len(entry.choice_text),
            input_tokens=output.input_tokens,
            context_tokens=output.context_tokens,
            truncated_context_tokens=output.truncated_context_tokens,
            is_greedy=output.is_greedy,
        )
