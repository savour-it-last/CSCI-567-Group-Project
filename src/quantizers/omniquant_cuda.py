from importlib import import_module
from typing import Literal

from pydantic import BaseModel

from src.models.base import ModelBundle
from src.models.native_quantizer import NativeQuantizationResult
from src.quantizers.omniquant import OmniQuantSettings
from src.quantizers.omniquant_cpu import OmniQuantCPUQuantizer


class OmniQuantCUDAConfig(BaseModel):
    method: Literal["omniquant"]
    implementation: Literal["cuda"]
    settings: OmniQuantSettings


class OmniQuantCUDAQuantizer(OmniQuantCPUQuantizer):
    """Same learned clipping/equivalence algorithm, with upstream CUDA AMP."""

    PATCH = "omniquant_cuda.patch"
    DEVICE_TYPE = "cuda"

    def convert(
        self, bundle: ModelBundle, texts: list[str]
    ) -> NativeQuantizationResult:
        torch = import_module("torch")
        if bundle.device.split(":")[0] != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("OmniQuant CUDA requires an available NVIDIA device")
        with torch.cuda.device(bundle.device):
            return super().convert(bundle, texts)
