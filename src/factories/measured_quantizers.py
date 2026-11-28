from src.models.base import BaseMeasuredQuantizer
from src.models.config import TopLevelConfig


class MeasuredQuantizerFactory:
    """Select the configured production backend for the requested method."""

    @staticmethod
    def create(name: str, config: TopLevelConfig) -> BaseMeasuredQuantizer:
        if config.quantization is not None and name == config.quantization.method:
            from src.factories.quantization_pipelines import QuantizationPipelineFactory

            return QuantizationPipelineFactory.create(config)
        raise NotImplementedError(f"Measured quantizer {name!r} is not implemented")
