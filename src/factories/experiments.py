"""
Factory of experiments
"""

import logging
from typing import Any, Generator

from base import BaseExperiment, BaseModelRunner
from src.experiments.multiple_choice import AccuracyExperiment


class DummyExperiment(BaseExperiment):
    def run(
        self, model: Any, model_runner: BaseModelRunner, input_data: Any
    ) -> Generator[dict[str, Any], None, None]:
        logging.info(f"model is given as {model}")
        # You run BaseModelRunner, but in this we expect a dummy.
        logging.info(f"model_runner provided {model_runner}")
        logging.info(f"dummy data {input_data}")
        for i in range(10):
            yield {"output": f"dummy_output_{i}"}


experiments_menu = {
    "dummy": DummyExperiment(),
    # TODO: Add the legitimate ones with model calls
}


# Per-run scoring settings are supplied when constructing a real experiment.
entry_experiments_menu: dict[str, type[AccuracyExperiment]] = {
    "accuracy": AccuracyExperiment
}
