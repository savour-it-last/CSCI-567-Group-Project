from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Generic, Protocol, Self, TypeVar

from pydantic import BaseModel

from base import BaseModelRunner
from src.models.observation import ObservationMetrics
from src.models.quantization import QuantizationMeasurement, QuantizationRequest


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
    parameter_count: int | None = None


EntryT = TypeVar("EntryT")
ResultT = TypeVar("ResultT", bound=BaseModel)


class BaseEntryExperiment(ABC, Generic[EntryT, ResultT]):
    @abstractmethod
    def execute(
        self, model: ModelBundle, model_runner: BaseModelRunner, entry: EntryT
    ) -> ResultT:
        """Execute one call entry and return one typed result, without file I/O."""


@dataclass(frozen=True)
class ObservedEntryResult(Generic[ResultT]):
    result: ResultT
    observations: dict[datetime, ObservationMetrics]


class BaseCallObserver(ABC):
    environment_id: str
    samples: dict[datetime, ObservationMetrics]

    @abstractmethod
    def metadata_values(self) -> dict[str, str | None]: ...

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> dict[datetime, ObservationMetrics]: ...


class BaseMeasuredQuantizer(ABC):
    @abstractmethod
    def quantize(
        self, model: ModelBundle, request: QuantizationRequest
    ) -> QuantizationMeasurement:
        """Run a fresh quantization including calibration/optimization; never reuse an artifact.

        Measure wall time and GPU allocator peak in the process doing the work.
        Subprocess adapters must instrument that child, not report parent counters.
        Publish the requested native artifact only on success. Forward-call
        observations inside calibration/optimization belong to the adapter.
        """
