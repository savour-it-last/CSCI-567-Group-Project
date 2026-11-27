from src.models.base import BaseMeasuredQuantizer
from src.models.config import TopLevelConfig


# Populate only with real adapters that measure their actual quantizing process.
# The original dummy quantizer is deliberately excluded from experiment execution.
class MeasuredQuantizerFactory:
    @staticmethod
    def create(name: str, config: TopLevelConfig) -> BaseMeasuredQuantizer:
        if name == "smoothquant":
            from src.pipelines.quantization import SmoothQuantPipelineRunner

            return SmoothQuantPipelineRunner(config)
        raise NotImplementedError(f"Measured quantizer {name!r} is not implemented")
