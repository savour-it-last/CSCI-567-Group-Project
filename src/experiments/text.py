from collections.abc import Mapping

from pydantic import BaseModel

from src.utils import RowUtils


class TextInputConfig(BaseModel):
    dataset: str
    split: str
    text_column: str


class TextInputValidator:
    @staticmethod
    def validate(row: Mapping[str, object], config: TextInputConfig) -> None:
        # Blank WikiText rows are valid source data; tokenization decides how to use them.
        if not isinstance(RowUtils.read_column(row, config.text_column), str):
            raise ValueError("The configured text column must contain text")
