from scripts.reproduction import ReproductionCLI, ReproductionConfig
from src.pipelines.quantization import SmoothQuantPipelineRunner
from src.quantizers.smoothquant import SmoothQuantConfig


class SmoothQuantReproduction:
    """Use the production module directly; no copied SmoothQuant algorithm."""

    def run(self, config: ReproductionConfig, *, restore: bool) -> str:
        ReproductionCLI.validate_environment(config)
        if (
            not isinstance(config.quantization, SmoothQuantConfig)
            or config.model_loading is None
            or config.experiments.quantization_cost is None
        ):
            raise ValueError(
                "SmoothQuant, loading and calibration settings are required"
            )
        config = config.model_copy(deep=True)
        assert (
            config.quantization is not None
            and config.model_loading is not None
            and config.experiments.quantization_cost is not None
        )
        settings = config.reproduction
        directory = ReproductionCLI.output(
            config, "smoothquant", config.quantization.settings.weight_bits
        )
        artifact = directory / "checkpoint"
        if restore and not artifact.exists():
            raise FileNotFoundError(artifact)
        config.model_loading.quantized_path = artifact
        config.quantization.settings.calibration_max_length = (
            settings.calibration_max_length
        )
        config.experiments.quantization_cost.execution.calibration_record_limit = (
            settings.calibration_records
        )
        config.experiments.quantization_cost.execution.output_file = (
            directory / "quantization_cost.csv"
        )
        if not artifact.exists():
            ReproductionCLI.inputs(config)
        bundle = SmoothQuantPipelineRunner(config).run()
        return ReproductionCLI.generate(
            bundle.model, bundle.tokenizer, bundle.device, settings
        )

    def main(self) -> None:
        config, restore, prepare = ReproductionCLI.read(ReproductionConfig)
        if prepare:
            raise ValueError(
                "SmoothQuant source is installed by the shared image; no prototype source is needed"
            )
        print(self.run(config, restore=restore))


if __name__ == "__main__":
    SmoothQuantReproduction().main()
