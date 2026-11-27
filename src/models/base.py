from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self


class ModelParameter(Protocol):
    @property
    def dtype(self) -> object: ...

    @property
    def device(self) -> object: ...

    def numel(self) -> int: ...


class LoadedModel(Protocol):
    """Small shared interface; concrete models retain their actual SDK types."""

    @property
    def training(self) -> bool: ...

    def to(self, device: str) -> Self: ...

    def eval(self) -> Self: ...

    def parameters(self) -> Iterator[ModelParameter]: ...


class LoadedTokenizer(Protocol):
    @property
    def vocab_size(self) -> int: ...


@dataclass(frozen=True)
class ModelBundle:
    model: LoadedModel
    tokenizer: LoadedTokenizer
    checkpoint_path: Path
    tokenizer_path: Path
    device: str
    dtype: str
