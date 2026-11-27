import logging
from typing import Any

from base import BaseModelRunner, ModelOutput, TokenUsage
from src.model_runners.likelihood import LikelihoodModelRunner


class DummyModelRunner(BaseModelRunner):
    def run(self, model: Any, input_data: Any, token_usage: TokenUsage) -> ModelOutput:
        """Runs the given model with the provided input data and returns the output."""
        logging.info(f"{model=}")
        logging.info(f"{input_data=}")
        return ModelOutput(output="dummy output", token_usage=token_usage)


model_runner_menu: dict[str, BaseModelRunner] = {
    "dummy": DummyModelRunner(),
    "likelihood": LikelihoodModelRunner(),
    # TODO: add other runners
}
