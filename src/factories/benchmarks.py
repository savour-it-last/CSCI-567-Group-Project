import logging
from typing import Any, Generator

from base import BaseBenchmark


class DummyBenchmark(BaseBenchmark):
    def run(self, input_data: Any) -> Generator[dict[str, Any], None, None]:
        """For a model output, you do benchmark calculations."""
        logging.info(f"{input_data=}")
        for i in range(10):
            yield {"observation": f"{i}"}


benchmark_menu = {
    "dummy": DummyBenchmark(),
    # TODO: Add other benchmarks
}
