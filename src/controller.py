from collections.abc import Iterable
from typing import Generator

from base import BaseModelRunner
from src.models.base import (
    BaseCallObserver,
    BaseEntryExperiment,
    EntryT,
    ModelBundle,
    ObservedEntryResult,
    ResultT,
)


class EntryController:
    """Execute one typed entry at a time and yield its result with observations."""

    def __init__(self, observer: BaseCallObserver) -> None:
        self.observer = observer

    def run_entries(
        self,
        entries: Iterable[EntryT],
        experiment: BaseEntryExperiment[EntryT, ResultT],
        model: ModelBundle,
        model_runner: BaseModelRunner,
    ) -> Generator[ObservedEntryResult[ResultT], None, None]:
        for entry in entries:
            self.observer.start()
            try:
                result = experiment.execute(model, model_runner, entry)
            finally:
                # Cleanup is mandatory on failures; exceptions are never swallowed.
                measurements = self.observer.stop()
            yield ObservedEntryResult(result, measurements)
