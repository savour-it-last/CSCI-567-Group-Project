from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.models.config import TopLevelConfig
    from src.pipelines.native_quantization import NativeQuantizationPipelineRunner
    from src.pipelines.quantization import SmoothQuantPipelineRunner


class QuantizationPipelineFactory:
    @staticmethod
    def create(
        config: TopLevelConfig,
    ) -> SmoothQuantPipelineRunner | NativeQuantizationPipelineRunner:
        if config.quantization is None:
            raise ValueError("Quantization settings are required")
        if config.quantization.method == "smoothquant":
            from src.pipelines.quantization import SmoothQuantPipelineRunner

            return SmoothQuantPipelineRunner(config)
        from src.pipelines.native_quantization import NativeQuantizationPipelineRunner

        return NativeQuantizationPipelineRunner(config)
