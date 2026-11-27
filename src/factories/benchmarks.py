import logging
from typing import Any, Generator

from base import BaseBenchmark
from src.benchmarks.accuracy import AccuracyBenchmark
from src.benchmarks.inference import InferenceBenchmark
from src.benchmarks.perplexity import PerplexityBenchmark


class DummyBenchmark(BaseBenchmark):
    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        """For a model output, you do benchmark calculations."""
        logging.info(f"{input_data=}")
        for i in range(10):
            yield {"observation": f"{i}"}


benchmark_menu: dict[str, BaseBenchmark] = {
    "dummy": DummyBenchmark(),
    "accuracy": AccuracyBenchmark(),
    "perplexity": PerplexityBenchmark(),
    "inference": InferenceBenchmark(),
    # TODO: Add other benchmarks
}
