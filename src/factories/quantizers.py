import logging
from typing import Any

from base import BaseQuantizer


class DummyQuantizer(BaseQuantizer):
    def quantize(self, model: Any, config: Any) -> str:
        """Quantizes the given model according to the provided quantization configuration and return path."""
        # TODO: IF model already exists in path with name, return path and put a logging warning.
        # TODO: If model is invalid, raise an exception.
        # TODO: Write quantization logic.
        logging.info(f"{model=}")
        logging.info(f"{config=}")
        return "dummy_path"


quantizer_menu: dict[str, BaseQuantizer] = {
    "dummy": DummyQuantizer(),
    # TODO: Add the other quantizations
}
