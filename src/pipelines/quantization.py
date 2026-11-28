from __future__ import annotations

import logging
import os
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast

import yaml
from pydantic import BaseModel, NonNegativeInt, PositiveInt

from src.datasets.datasets import DatasetConfig
from src.experiments.text import TextInputConfig
from src.models.base import BaseMeasuredQuantizer, LoadedModel, ModelBundle
from src.models.model_loader import HuggingFaceModelLoader
from src.models.quantization import QuantizationMeasurement, QuantizationRequest
from src.quantizers.smoothquant import (
    SmoothQuantConfig,
    SmoothQuantizer,
    SmoothQuantResult,
    SmoothQuantSettings,
    SmoothQuantSource,
)
from src.utils import PathUtils

if TYPE_CHECKING:
    from src.models.config import TopLevelConfig


class SmoothQuantCalibration(TextInputConfig):
    samples: PositiveInt
    minimum_text_characters: NonNegativeInt
    shuffle_seed: NonNegativeInt | None
    dataset_source: DatasetConfig


class SmoothQuantArtifact(BaseModel):
    format: Literal["smoothquant_accuracy_v2"] = "smoothquant_accuracy_v2"
    source_revision: str
    compatibility_patch: str
    model_source: str
    model_revision: str
    settings: SmoothQuantSettings
    calibration: SmoothQuantCalibration
    converted_layers: tuple[str, ...]
    torch_version: str
    transformers_version: str
    parameter_count: PositiveInt


class SmoothQuantPipelineRunner(BaseMeasuredQuantizer):
    """Own native artifact I/O and timing around the pure SmoothQuant module."""

    MANIFEST = "artifact.yaml"
    STATE = "model.pt"

    def __init__(self, config: TopLevelConfig) -> None:
        if (
            not isinstance(config.quantization, SmoothQuantConfig)
            or config.model_loading is None
        ):
            raise ValueError(
                "SmoothQuant requires quantization and model_loading settings"
            )
        self.config = config
        self.recipe = config.quantization
        self.loading = config.model_loading
        self.calibration = self.calibration_settings()

    def source_identity(self) -> dict[str, str]:
        return {
            "revision": SmoothQuantSource.REVISION,
            "patch": SmoothQuantSource.PATCH,
        }

    def calibration_settings(self) -> SmoothQuantCalibration:
        source = self.config.experiments.quantization_cost
        if source is None:
            raise ValueError(
                "SmoothQuant requires quantization_cost execution settings"
            )
        if (
            source.execution.quantizer != self.recipe.method
            or source.execution.calibration_record_limit is None
            or not source.execution.drop_blank_text
        ):
            raise ValueError(
                "SmoothQuant requires a fixed nonblank calibration sample count"
            )
        return SmoothQuantCalibration(
            dataset=source.dataset,
            split=source.split,
            text_column=source.text_column,
            samples=source.execution.calibration_record_limit,
            minimum_text_characters=source.execution.minimum_text_characters,
            shuffle_seed=source.execution.calibration_shuffle_seed,
            dataset_source=self.config.datasets[source.dataset],
        )

    def _manifest(
        self, result: SmoothQuantResult, parameters: int
    ) -> SmoothQuantArtifact:
        selected = self.config.models[self.config.run.model]
        return SmoothQuantArtifact(
            source_revision=SmoothQuantSource.REVISION,
            compatibility_patch=SmoothQuantSource.PATCH,
            model_source=selected.source,
            model_revision=selected.revision,
            settings=self.recipe.settings,
            calibration=self.calibration,
            converted_layers=result.converted_layers,
            torch_version=str(import_module("torch").__version__),
            transformers_version=str(import_module("transformers").__version__),
            parameter_count=parameters,
        )

    def save(self, result: SmoothQuantResult, path: Path, parameters: int) -> None:
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish a complete directory, never a half-written checkpoint.
        with TemporaryDirectory(prefix=".smoothquant-", dir=path.parent) as temporary:
            staging = Path(temporary) / "checkpoint"
            staging.mkdir()
            model = cast(Any, result.bundle.model)
            import_module("torch").save(model.state_dict(), staging / self.STATE)
            model.config.save_pretrained(staging)
            cast(Any, result.bundle.tokenizer).save_pretrained(staging)
            (staging / self.MANIFEST).write_text(
                yaml.safe_dump(
                    self._manifest(result, parameters).model_dump(mode="json")
                )
            )
            if path.exists():
                raise FileExistsError(path)
            os.replace(staging, path)

    def load(self, path: Path) -> ModelBundle:
        manifest = SmoothQuantArtifact.model_validate(
            yaml.safe_load((path / self.MANIFEST).read_text())
        )
        selected = self.config.models[self.config.run.model]
        if (
            manifest.source_revision != SmoothQuantSource.REVISION
            or manifest.compatibility_patch != SmoothQuantSource.PATCH
            or manifest.settings != self.recipe.settings
            or manifest.calibration != self.calibration
            or manifest.model_source != selected.source
            or manifest.model_revision != selected.revision
        ):
            raise ValueError(
                "Saved SmoothQuant recipe or model differs from the config"
            )
        torch = import_module("torch")
        HuggingFaceModelLoader._validate_device(torch, self.loading.device)
        transformers = import_module("transformers")
        architecture = transformers.AutoConfig.from_pretrained(
            str(path), local_files_only=True
        )
        model = (
            transformers.AutoModelForCausalLM.from_config(
                architecture,
                torch_dtype=getattr(torch, self.loading.dtype),
                attn_implementation=self.loading.attention_implementation,
            )
            .to(self.loading.device)
            .eval()
        )
        bundle = ModelBundle(
            model=cast(LoadedModel, model),
            tokenizer=HuggingFaceModelLoader.load_tokenizer(path, self.loading),
            checkpoint_path=path,
            tokenizer_path=path,
            device=self.loading.device,
            dtype=self.loading.dtype,
            parameter_count=manifest.parameter_count,
        )
        state = torch.load(
            path / self.STATE, map_location=self.loading.device, weights_only=True
        )
        return SmoothQuantizer(self.recipe.settings).restore(
            bundle, state, manifest.converted_layers
        )

    def quantize(
        self, model: ModelBundle, request: QuantizationRequest
    ) -> QuantizationMeasurement:
        if request.artifact_path.exists():
            raise FileExistsError(request.artifact_path)
        if len(request.calibration_texts) != self.calibration.samples or any(
            len(text.strip()) < self.calibration.minimum_text_characters
            for text in request.calibration_texts
        ):
            raise ValueError(
                "SmoothQuant calibration sample count or length differs from config"
            )
        torch = import_module("torch")
        parameters = sum(parameter.numel() for parameter in model.model.parameters())
        device = torch.device(model.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        started = perf_counter()
        result = SmoothQuantizer(self.recipe.settings).quantize(
            model, request.calibration_texts
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        elapsed = perf_counter() - started
        peak = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None
        )
        # Cost covers calibration+smoothing+conversion; native save is outside timing.
        self.save(result, request.artifact_path, parameters)
        return QuantizationMeasurement(
            artifact_path=request.artifact_path,
            elapsed_seconds=elapsed,
            peak_gpu_memory_bytes=peak,
            measurement_scope="in_process",
            measurement_process_id=os.getpid(),
            measurement_device=model.device,
            measurement_torch_version=str(torch.__version__),
        )

    def ensure(self) -> Path:
        from src.datasets.dataset_downloader import DatasetDownloader
        from src.model_runners.quantization import QuantizationModelRunner
        from src.models.model_downloader import ModelDownloader
        from src.observers.environment import EnvironmentObserver
        from src.pipeline_runner import PipelineRunner, QuantizationCostPipelineRunner

        if self.loading.quantized_path is None:
            raise ValueError("Set model_loading.quantized_path to select SmoothQuant")
        path = PathUtils.resolve(
            self.config.top_level_path, self.loading.quantized_path
        )
        if path.exists():
            logging.warning(
                "Quantized model already exists; skipping quantization: %s", path
            )
            return path
        source = self.config.experiments.quantization_cost
        if source is None:
            raise ValueError(
                "Automatic quantization requires quantization_cost execution settings"
            )
        datasets = PipelineRunner(self.config, ModelDownloader(), DatasetDownloader())
        # Acquisition is linear: reuse/download full weights, then quantize once.
        if self.loading.checkpoint_path is None:
            datasets.download_model()
        observer = EnvironmentObserver(self.loading.device, source.execution.observer)
        QuantizationCostPipelineRunner(
            self.config, datasets, QuantizationModelRunner(self), observer
        ).run(artifact_path=path)
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    def run(self) -> ModelBundle:
        # Downstream stages consume the artifact on disk, as a separate run would.
        return self.load(self.ensure())
