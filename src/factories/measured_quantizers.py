from src.models.base import BaseMeasuredQuantizer
from src.models.config import TopLevelConfig


# Populate only with real adapters that measure their actual quantizing process.
# The original dummy quantizer is deliberately excluded from experiment execution.
class MeasuredQuantizerFactory:
    @staticmethod
    def create(name: str, config: TopLevelConfig) -> BaseMeasuredQuantizer:
        if config.quantization is not None and name == config.quantization.method:
            from src.factories.quantization_pipelines import QuantizationPipelineFactory

            return QuantizationPipelineFactory.create(config)
        raise NotImplementedError(f"Measured quantizer {name!r} is not implemented")
