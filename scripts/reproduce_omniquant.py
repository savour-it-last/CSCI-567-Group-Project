from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)

from scripts.reproduction import (
    ReproductionCLI,
    ReproductionConfig,
    SourceSettings,
)
from src.models.model_loader import HuggingFaceModelLoader
from src.pipeline_runner import ModelLoadingPipelineRunner
from src.utils import PathUtils


class OmniQuantPrototypeSettings(BaseModel):
    source: SourceSettings
    weight_bits: Literal[4, 8]
    activation_bits: Literal[8]
    weight_symmetric: Literal[False]
    activation_symmetric: Literal[True]
    epochs: PositiveInt
    batch_size: PositiveInt
    seed: NonNegativeInt
    lwc: Literal[True]
    let: Literal[True]
    # Explicit upstream trial choices; not reported in the paper.
    augmented_loss: bool
    deactivate_amp: bool
    probability_bits: Literal[16]
    weight_group_size: int | None
    weight_quantization: Literal["per_channel"]
    activation_quantization: Literal["per_token"]
    alpha: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    let_lr: PositiveFloat
    lwc_lr: PositiveFloat
    weight_decay: NonNegativeFloat
    text_separator: str
    comparison_rtol: PositiveFloat
    comparison_atol: PositiveFloat
    # Fixed by the pinned upstream class/architecture, not tuning parameters.
    linear_operators_per_layer: Literal[7]
    lwc_initial_value: Literal[4]


class OmniQuantReproductionConfig(ReproductionConfig):
    omniquant_prototype: OmniQuantPrototypeSettings


class OmniQuantReproduction:
    """Unintegrated prototype; replace this dispatch with the main adapter once validated."""

    @staticmethod
    def run(config: OmniQuantReproductionConfig, *, restore: bool) -> None:
        ReproductionCLI.validate_environment(config)
        settings = config.omniquant_prototype
        source = ReproductionCLI.source(
            config, settings.source, "omniquant_compat.patch", prepare=False
        )
        # Upstream uses top-level package names. One method per Python process.
        import sys

        sys.path.insert(0, str(source))
        from scripts.prototypes.omniquant import OmniQuantSmoke

        assert config.model_loading is not None
        calibration = config.experiments.quantization_cost
        if calibration is None:
            raise ValueError("Calibration source is required")
        directory = ReproductionCLI.output(config, "omniquant", settings.weight_bits)
        artifact = directory / "checkpoint"
        if restore and not (artifact / "model.pt").exists():
            raise FileNotFoundError(artifact / "model.pt")
        import yaml

        recipe_path = directory / "recipe.yaml"
        recipe = {
            "model": config.models[config.run.model].model_dump(mode="json"),
            "settings": settings.model_dump(mode="json"),
            "records": config.reproduction.calibration_records,
            "length": config.reproduction.calibration_max_length,
            "dtype": config.model_loading.dtype,
            "add_special_tokens": config.reproduction.add_special_tokens,
            "calibration": config.datasets[calibration.dataset].model_dump(mode="json"),
            "split": calibration.split,
            "text_column": calibration.text_column,
        }
        if (artifact / "model.pt").exists() and (
            not recipe_path.exists()
            or yaml.safe_load(recipe_path.read_text()) != recipe
        ):
            raise ValueError("Saved OmniQuant recipe differs; use a fresh output_path")
        # Restoration still needs the original architecture; reuse shared acquisition.
        ReproductionCLI.inputs(config)
        if config.reproduction.calibration_records % settings.batch_size:
            raise ValueError("calibration_records must be divisible by batch_size")
        checkpoint, tokenizer = ModelLoadingPipelineRunner(
            config, HuggingFaceModelLoader()
        ).full_paths()
        dataset = config.datasets[calibration.dataset]
        values = settings.model_dump(
            exclude={
                "source",
                "text_separator",
                "comparison_rtol",
                "comparison_atol",
                "linear_operators_per_layer",
                "lwc_initial_value",
            }
        )
        values.update(
            samples=config.reproduction.calibration_records,
            sequence_length=config.reproduction.calibration_max_length,
        )
        trial = OmniQuantSmoke(
            {
                "root": str(directory),
                "source_path": str(source),
                "checkpoint_path": str(checkpoint),
                "tokenizer_path": str(tokenizer),
                "loading": config.model_loading.model_dump(mode="json"),
                "add_special_tokens": config.reproduction.add_special_tokens,
                "dataset_path": str(
                    PathUtils.resolve(
                        config.top_level_path, config.paths.datasets / dataset.folder
                    )
                ),
                "device": config.model_loading.device,
                "dtype": config.model_loading.dtype,
                "environment": config.reproduction.environment.model_dump(),
                "model_id": config.models[config.run.model].source,
                "model_revision": config.models[config.run.model].revision,
                "dataset_id": dataset.source,
                "dataset_subset": dataset.subset,
                "dataset_revision": dataset.revision,
                "dataset_split": calibration.split,
                "text_column": calibration.text_column,
                "text_separator": settings.text_separator,
                "prompt": config.reproduction.prompt,
                "max_new_tokens": config.reproduction.max_new_tokens,
                "linear_operators_per_layer": settings.linear_operators_per_layer,
                "lwc_initial_value": settings.lwc_initial_value,
                "comparison_rtol": settings.comparison_rtol,
                "comparison_atol": settings.comparison_atol,
                "quantization": values,
            }
        )
        trial.artifact = artifact
        trial.environment()
        if restore:
            trial.restore()
        elif (artifact / "model.pt").exists():
            import logging

            logging.warning("OmniQuant repro artifact exists; restoring: %s", artifact)
            trial.restore()
        else:
            trial.train()
            recipe_path.write_text(yaml.safe_dump(recipe))

    def main(self) -> None:
        config, restore, prepare = ReproductionCLI.read(OmniQuantReproductionConfig)
        if prepare:
            path = ReproductionCLI.source(
                config,
                config.omniquant_prototype.source,
                "omniquant_compat.patch",
                prepare=True,
            )
            print(f"Prepared {path}; no model loaded")
            return
        self.run(config, restore=restore)


if __name__ == "__main__":
    OmniQuantReproduction().main()
