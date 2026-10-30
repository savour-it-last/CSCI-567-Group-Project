"""
Base Classes for Quantization, Model Running, Experimentation and Benchmarking
"""

from abc import ABC, abstractmethod
from datetime import datetime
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


class EnvironmentMetrics(BaseModel):
    cpu_usage: float
    memory_usage: float
    gpu_usage: float | None = None


class BaseQuantizer(ABC):
    @abstractmethod
    def quantize(self, model: Any, config: Any) -> str:
        """Quantizes the given model according to the provided quantization configuration and return path."""
        # TODO: IF model already exists in path with name, return path and put a logging warning.
        # TODO: If model is invalid, raise an exception.
        # TODO: Write quantization logic.
        pass


class BaseModelRunner(ABC):
    @abstractmethod
    def run(self, model: Any, input_data: Any, token_usage: TokenUsage) -> ModelOutput:
        """Runs the given model with the provided input data and returns the output."""
        # TODO: If model is invalid, raise an exception.
        # TODO: Write model running logic.
        pass


class BaseObserver(ABC):
    @abstractmethod
    def start(self) -> None:
        """Observe system resources"""
        # TODO: If model is invalid, raise an exception.
        # TODO: Write observation logic.
        # TODO: If any timestamp has an issue, call out an error and leave None values for it.
        pass

    @abstractmethod
    def stop(self) -> dict[datetime, EnvironmentMetrics]:
        """Stop observing system resources and return the collected metrics."""
        # TODO: Return a dictionary of per timestamp metrics.
        pass


class BaseExperiment(ABC):
    @abstractmethod
    def run(
        self, model: Any, model_runner: BaseModelRunner, input_data: Any
    ) -> Generator[dict[str, Any], None, None]:
        """Runs the experiment with the given model, input data, and quantization configuration."""
        # TODO: Implement experiment running logic.
        pass


class BaseBenchmark(ABC):
    @abstractmethod
    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        """For a model output, you do benchmark calculations."""
        # TODO: Add a check to see if all columns required for benchmark are present in the model output.
        # TODO: Implement benchmark running logic.
        pass
