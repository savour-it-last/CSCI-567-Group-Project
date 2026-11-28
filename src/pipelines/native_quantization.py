from __future__ import annotations

import logging
import os
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast

import yaml
from pydantic import BaseModel, PositiveInt

from src.models.base import BaseMeasuredQuantizer, LoadedModel, ModelBundle
from src.models.model_loader import HuggingFaceModelLoader
from src.models.native_quantizer import BaseNativeQuantizer, NativeQuantizationResult
from src.models.quantization import QuantizationMeasurement, QuantizationRequest
from src.pipelines.quantization import SmoothQuantCalibration
from src.pipelines.quantizer_source import QuantizerSourcePipeline
from src.quantizers.omniquant_cpu import OmniQuantCPUConfig, OmniQuantCPUQuantizer
from src.quantizers.omniquant_cuda import OmniQuantCUDAConfig, OmniQuantCUDAQuantizer
from src.quantizers.spinquant_cpu import SpinQuantCPUConfig, SpinQuantCPUQuantizer
from src.quantizers.spinquant_cuda import SpinQuantCUDAConfig, SpinQuantCUDAQuantizer
from src.utils import PathUtils

if TYPE_CHECKING:
    from src.models.config import TopLevelConfig


class NativeQuantizationArtifact(BaseModel):
    format: Literal["cpu_quantization_accuracy_v1", "cuda_quantization_accuracy_v1"] = (
        "cpu_quantization_accuracy_v1"
    )
    recipe: (
        SpinQuantCPUConfig
        | OmniQuantCPUConfig
        | OmniQuantCUDAConfig
        | SpinQuantCUDAConfig
    )
    source_identity: dict[str, str]
    calibration: SmoothQuantCalibration
    model_source: str
    model_revision: str
    parameter_count: PositiveInt
    converted_layers: tuple[str, ...]
    torch_version: str
    transformers_version: str


class NativeQuantizationPipelineRunner(BaseMeasuredQuantizer):
    """Production file boundary shared by native quantizers; algorithms perform no I/O."""

    def __init__(self, config: TopLevelConfig) -> None:
        if (
            not isinstance(
                config.quantization,
                (
                    SpinQuantCPUConfig,
                    OmniQuantCPUConfig,
                    OmniQuantCUDAConfig,
                    SpinQuantCUDAConfig,
                ),
            )
            or config.model_loading is None
        ):
            raise ValueError("A native quantizer recipe and model_loading are required")
        self.config, self.recipe, self.loading = (
            config,
            config.quantization,
            config.model_loading,
        )
        if self.loading.device.split(":")[0] != self.recipe.implementation:
            raise ValueError(
                f"Selected implementation requires model_loading.device: {self.recipe.implementation}"
            )
        if self.recipe.implementation == "cuda":
            HuggingFaceModelLoader._validate_device(
                import_module("torch"), self.loading.device
            )
        if isinstance(self.recipe, SpinQuantCPUConfig):
            self.backend: BaseNativeQuantizer = SpinQuantCPUQuantizer(
                self.recipe.settings
            )
            patch = SpinQuantCPUQuantizer.PATCH
        elif isinstance(self.recipe, SpinQuantCUDAConfig):
            self.backend = SpinQuantCUDAQuantizer(self.recipe.settings)
            patch = SpinQuantCUDAQuantizer.PATCH
        elif isinstance(self.recipe, OmniQuantCUDAConfig):
            self.backend = OmniQuantCUDAQuantizer(self.recipe.settings)
            patch = OmniQuantCUDAQuantizer.PATCH
        else:
            self.backend = OmniQuantCPUQuantizer(self.recipe.settings)
            patch = OmniQuantCPUQuantizer.PATCH
        self.source = QuantizerSourcePipeline(
            self.recipe.settings.source, config.top_level_path, patch
        )
        self.source.activate()
        cost = config.experiments.quantization_cost
        if cost is None or cost.execution.calibration_record_limit is None:
            raise ValueError("Configure a finite calibration record count")
        if (
            cost.execution.quantizer != self.recipe.method
            or not cost.execution.drop_blank_text
        ):
            raise ValueError(
                "Calibration method must match and blank text must be filtered"
            )
        self.calibration = SmoothQuantCalibration(
            dataset=cost.dataset,
            split=cost.split,
            text_column=cost.text_column,
            samples=cost.execution.calibration_record_limit,
            minimum_text_characters=cost.execution.minimum_text_characters,
            shuffle_seed=cost.execution.calibration_shuffle_seed,
            dataset_source=config.datasets[cost.dataset],
        )

    def source_identity(self) -> dict[str, str]:
        return self.source.identity()

    def save(
        self, result: NativeQuantizationResult, path: Path, parameters: int
    ) -> None:
        if path.exists():
            raise FileExistsError(path)
        model = cast(Any, result.bundle.model)
        selected = self.config.models[self.config.run.model]
        torch = import_module("torch")
        manifest = NativeQuantizationArtifact(
            format="cuda_quantization_accuracy_v1"
            if self.recipe.implementation == "cuda"
            else "cpu_quantization_accuracy_v1",
            recipe=self.recipe,
            source_identity=self.source_identity(),
            calibration=self.calibration,
            model_source=selected.source,
            model_revision=selected.revision,
            parameter_count=parameters,
            converted_layers=result.converted_layers,
            torch_version=str(torch.__version__),
            transformers_version=str(import_module("transformers").__version__),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=f".{self.recipe.method}-", dir=path.parent
        ) as temporary:
            staging = Path(temporary) / "checkpoint"
            staging.mkdir()
            torch.save(
                {"model": model.state_dict(), "learned_state": result.learned_state},
                staging / "model.pt",
            )
            model.config.save_pretrained(staging)
            cast(Any, result.bundle.tokenizer).save_pretrained(staging)
            (staging / "artifact.yaml").write_text(
                yaml.safe_dump(manifest.model_dump(mode="json"))
            )
            if path.exists():
                raise FileExistsError(path)
            os.replace(staging, path)

    def load(self, path: Path) -> ModelBundle:
        manifest = NativeQuantizationArtifact(
            **yaml.safe_load((path / "artifact.yaml").read_text())
        )
        selected = self.config.models[self.config.run.model]
        if (
            manifest.recipe != self.recipe
            or manifest.calibration != self.calibration
            or manifest.source_identity != self.source_identity()
            or manifest.model_source != selected.source
            or manifest.model_revision != selected.revision
        ):
            raise ValueError(
                "Saved native quantization recipe/source differs from the config"
            )
        torch = import_module("torch")
        architecture = import_module("transformers").AutoConfig.from_pretrained(
            str(path), local_files_only=True
        )
        architecture._attn_implementation = self.loading.attention_implementation
        model = self.backend.construct(architecture, getattr(torch, self.loading.dtype))
        saved = torch.load(
            path / "model.pt", map_location=self.loading.device, weights_only=True
        )
        self.backend.restore_state(model, saved["model"])
        model.to(self.loading.device).eval()
        return ModelBundle(
            model=cast(LoadedModel, model),
            tokenizer=HuggingFaceModelLoader.load_tokenizer(path, self.loading),
            checkpoint_path=path,
            tokenizer_path=path,
            device=self.loading.device,
            dtype=self.loading.dtype,
            parameter_count=manifest.parameter_count,
        )

    def quantize(
        self, model: ModelBundle, request: QuantizationRequest
    ) -> QuantizationMeasurement:
        if request.artifact_path.exists():
            raise FileExistsError(request.artifact_path)
        if len(request.calibration_texts) != self.calibration.samples:
            raise ValueError("Calibration sample count differs from config")
        parameters = sum(parameter.numel() for parameter in model.model.parameters())
        torch = import_module("torch")
        device = torch.device(model.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        result = self.backend.convert(model, request.calibration_texts)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        peak = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None
        )
        # Native serialization is outside quantization timing, as for SmoothQuant.
        self.save(result, request.artifact_path, parameters)
        return QuantizationMeasurement(
            artifact_path=request.artifact_path,
            elapsed_seconds=elapsed,
            peak_gpu_memory_bytes=peak,
            measurement_scope="in_process",
            measurement_process_id=os.getpid(),
            measurement_device=model.device,
            measurement_torch_version=str(import_module("torch").__version__),
        )

    def ensure(self) -> Path:
        from src.datasets.dataset_downloader import DatasetDownloader
        from src.model_runners.quantization import QuantizationModelRunner
        from src.models.model_downloader import ModelDownloader
        from src.observers.environment import EnvironmentObserver
        from src.pipeline_runner import PipelineRunner, QuantizationCostPipelineRunner

        if self.loading.quantized_path is None:
            raise ValueError(
                "Set model_loading.quantized_path to select a native artifact"
            )
        path = PathUtils.resolve(
            self.config.top_level_path, self.loading.quantized_path
        )
        if path.exists():
            logging.warning("Quantized model exists; skipping: %s", path)
            return path
        cost = self.config.experiments.quantization_cost
        assert cost is not None
        datasets = PipelineRunner(self.config, ModelDownloader(), DatasetDownloader())
        if self.loading.checkpoint_path is None:
            datasets.download_model()
        QuantizationCostPipelineRunner(
            self.config,
            datasets,
            QuantizationModelRunner(self),
            EnvironmentObserver(self.loading.device, cost.execution.observer),
        ).run(artifact_path=path)
        if not path.exists():
            raise FileNotFoundError(path)
        return path

    def run(self) -> ModelBundle:
        return self.load(self.ensure())
