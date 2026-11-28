import argparse
from pathlib import Path

from src.models.config import TopLevelConfig
from src.pipeline_runner import PipelineRunner
from src.pipelines.quantizer_source import QuantizerSourcePipeline
from src.quantizers.spinquant_cpu import SpinQuantCPUConfig, SpinQuantCPUQuantizer


class QuantizerSourcePreparation:
    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        self.prepare(config)

    @staticmethod
    def prepare(config: TopLevelConfig) -> None:
        recipe = config.quantization
        if not isinstance(recipe, SpinQuantCPUConfig):
            raise ValueError("Select a CPU quantizer recipe")
        QuantizerSourcePipeline(
            recipe.settings.source, config.top_level_path, SpinQuantCPUQuantizer.PATCH
        ).prepare()
        print("Pinned CPU quantizer source prepared; no model or dataset downloaded")


if __name__ == "__main__":
    QuantizerSourcePreparation().run()
