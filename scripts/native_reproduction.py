from scripts.prepare_quantizer_source import QuantizerSourcePreparation
from scripts.reproduction import ReproductionCLI, ReproductionConfig
from src.datasets.dataset_downloader import DatasetDownloader
from src.factories.measured_quantizers import MeasuredQuantizerFactory
from src.model_runners.quantization import QuantizationModelRunner
from src.models.model_downloader import ModelDownloader
from src.models.model_loader import HuggingFaceModelLoader
from src.observers.environment import EnvironmentObserver
from src.pipeline_runner import (
    ModelLoadingPipelineRunner,
    PipelineRunner,
    QuantizationCostPipelineRunner,
)
from src.utils import PathUtils


class NativeReproduction:
    @staticmethod
    def run(config: ReproductionConfig, method: str, *, restore: bool) -> str:
        ReproductionCLI.validate_environment(config)
        recipe, loading = config.quantization, config.model_loading
        cost = config.experiments.quantization_cost
        if recipe is None or recipe.method != method or loading is None or cost is None:
            raise ValueError(f"Configure the {method} production recipe")
        if loading.quantized_path is None:
            raise ValueError("Configure model_loading.quantized_path")
        artifact = PathUtils.resolve(config.top_level_path, loading.quantized_path)
        if restore and not artifact.exists():
            raise FileNotFoundError(artifact)
        if not artifact.exists():
            ReproductionCLI.inputs(config)
            measured = config.model_copy(deep=True)
            assert measured.model_loading is not None
            measured.model_loading.quantized_path = None
            datasets = PipelineRunner(measured, ModelDownloader(), DatasetDownloader())
            QuantizationCostPipelineRunner(
                measured,
                datasets,
                QuantizationModelRunner(
                    MeasuredQuantizerFactory.create(method, measured)
                ),
                EnvironmentObserver(loading.device, cost.execution.observer),
            ).run()
        bundle = ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
        return ReproductionCLI.generate(
            bundle.model, bundle.tokenizer, bundle.device, config.reproduction
        )

    @staticmethod
    def main(method: str) -> None:
        config, restore, prepare = ReproductionCLI.read(ReproductionConfig)
        if prepare:
            QuantizerSourcePreparation.prepare(config)
            return
        print(NativeReproduction.run(config, method, restore=restore))
