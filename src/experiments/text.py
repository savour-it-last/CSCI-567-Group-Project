from collections.abc import Iterable, Mapping
from typing import Protocol, cast

from pydantic import BaseModel

from src.models.base import LoadedTokenizer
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


class _CorpusTokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


class TextCorpusTokenizer:
    @staticmethod
    def encode(
        texts: Iterable[str],
        tokenizer: LoadedTokenizer,
        separator: str,
        add_special_tokens: bool,
    ) -> list[int]:
        return cast(_CorpusTokenizer, tokenizer).encode(
            separator.join(texts), add_special_tokens=add_special_tokens
        )
