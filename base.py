"""Shared model-call and benchmark contracts."""

from abc import ABC, abstractmethod
from typing import Any, Generator

from pydantic import BaseModel


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ModelOutput(BaseModel):
    output: str
    token_usage: TokenUsage


class BaseModelRunner(ABC):
    @abstractmethod
    def run(self, model: Any, input_data: Any, token_usage: TokenUsage) -> ModelOutput:
        """Runs the given model with the provided input data and returns the output."""
        pass


class BaseBenchmark(ABC):
    @abstractmethod
    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        """For a model output, you do benchmark calculations."""
        pass
