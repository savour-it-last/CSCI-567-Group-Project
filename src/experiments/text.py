from collections.abc import Mapping

from pydantic import BaseModel

from src.experiments.columns import read_column


class TextInputConfig(BaseModel):
    dataset: str
    split: str
    text_column: str


def validate_text_input(row: Mapping[str, object], config: TextInputConfig) -> None:
    # Blank WikiText rows are valid source data; tokenization decides how to use them.
    if not isinstance(read_column(row, config.text_column), str):
        raise ValueError("The configured text column must contain text")
