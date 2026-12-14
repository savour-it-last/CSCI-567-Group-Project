from contextlib import nullcontext
from importlib import import_module
from typing import Any, Literal

from pydantic import BaseModel, NonNegativeFloat, NonNegativeInt

from src.models.base import ModelBundle
from src.models.native_quantizer import NativeQuantizationResult
from src.quantizers.spinquant import SpinQuantSettings
from src.quantizers.spinquant_cpu import SpinQuantCPUQuantizer


class SpinQuantCUDASettings(SpinQuantSettings):
    # Official rotation launch uses cosine scheduling and BF16. The CPU reference
    # retains its documented constant-LR/no-autocast policy unchanged.
    lr_scheduler: Literal["constant", "cosine"]
    warmup_steps: NonNegativeInt
    max_grad_norm: NonNegativeFloat
    optimization_autocast: Literal["bfloat16"] | None


class SpinQuantCUDAConfig(BaseModel):
    method: Literal["spinquant"]
    implementation: Literal["cuda"]
    settings: SpinQuantCUDASettings


class SpinQuantCUDAQuantizer(SpinQuantCPUQuantizer):
    """SGDG rotation learning and RTN using the compiled CUDA Hadamard operator."""

    PATCH = "spinquant_cuda.patch"
    DEVICE_TYPE = "cuda"

    def __init__(self, settings: SpinQuantCUDASettings) -> None:
        super().__init__(settings)
        self.cuda_settings = settings
        if settings.warmup_steps >= settings.optimization_steps:
            raise ValueError("Warmup must be shorter than rotation optimization")

    def training_context(self) -> Any:
        if self.cuda_settings.optimization_autocast is None:
            return nullcontext()
        torch = import_module("torch")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Configured BF16 rotation learning is unsupported")
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def learning_rate_schedule(self, optimizer: Any) -> Any:
        return import_module("transformers").get_scheduler(
            name=self.cuda_settings.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=self.cuda_settings.warmup_steps,
            num_training_steps=self.settings.optimization_steps,
        )

    def clip_gradients(self, parameters: list[Any]) -> None:
        if self.cuda_settings.max_grad_norm:
            import_module("torch").nn.utils.clip_grad_norm_(
                parameters, self.cuda_settings.max_grad_norm, error_if_nonfinite=True
            )

    def convert(
        self, bundle: ModelBundle, texts: list[str]
    ) -> NativeQuantizationResult:
        torch = import_module("torch")
        if bundle.device.split(":")[0] != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("SpinQuant CUDA requires an available NVIDIA device")
        with torch.cuda.device(bundle.device):
            return super().convert(bundle, texts)
