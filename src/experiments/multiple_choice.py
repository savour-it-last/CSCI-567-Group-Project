from collections.abc import Mapping
from typing import cast

from pydantic import BaseModel

from src.utils import RowUtils


class AccuracyColumns(BaseModel):
    question: str
    choices: list[str]
    answer: str
    choice_labels: str | None


class AccuracyInputConfig(BaseModel):
    split: str
    columns: AccuracyColumns


class AccuracyConfig(BaseModel):
    datasets: dict[str, AccuracyInputConfig]


class AccuracyInputValidator:
    @staticmethod
    def validate(row: Mapping[str, object], columns: AccuracyColumns) -> None:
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
