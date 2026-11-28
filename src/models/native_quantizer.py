from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.models.base import ModelBundle


@dataclass(frozen=True)
class NativeQuantizationResult:
    bundle: ModelBundle
    # Tensor dictionaries vary with layer names; they are native checkpoint state.
    learned_state: dict[str, Any]
    converted_layers: tuple[str, ...]


class BaseNativeQuantizer(ABC):
    @abstractmethod
    def convert(
        self, bundle: ModelBundle, texts: list[str]
    ) -> NativeQuantizationResult: ...

    @abstractmethod
    def construct(self, architecture: Any, dtype: Any) -> Any: ...

    def restore_state(self, model: Any, state: dict[str, Any]) -> None:
        model.load_state_dict(state, strict=True)
