from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Annotated, Literal, Protocol, cast

from pydantic import BaseModel, Field

from src.models.base import LoadedModel, LoadedTokenizer, ModelBundle


class ModelLoadingConfig(BaseModel):
    quantized_path: Path | None = None
    checkpoint_path: Path | None
    tokenizer_path: Path | None
    device: Annotated[str, Field(min_length=1)]
    dtype: Literal["float16", "float32", "bfloat16"]
    trust_remote_code: bool
    local_files_only: bool
    low_cpu_mem_usage: bool
    use_fast_tokenizer: bool
    use_safetensors: bool
    attention_implementation: Literal["eager", "sdpa", "flash_attention_2"]


class _Device(Protocol):
    @property
    def type(self) -> str: ...

    @property
    def index(self) -> int | None: ...


class HuggingFaceModelLoader:
    """Load full HF checkpoints for either model family; never run inference."""

    @staticmethod
    def _validate_device(torch: ModuleType, name: str) -> None:
        device = cast(_Device, torch.device(name))
        if device.type == "cpu":
            return
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"Requested CUDA device is unavailable: {name}")
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise ValueError(f"Requested CUDA device index is unavailable: {name}")
            return
        if device.type == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("Requested MPS device is unavailable")
            return
        raise ValueError(f"Unsupported model-loading device: {name}")

    @staticmethod
    def load_tokenizer(
        tokenizer_path: Path, config: ModelLoadingConfig
    ) -> LoadedTokenizer:
        transformers = import_module("transformers")
        return cast(
            LoadedTokenizer,
            transformers.AutoTokenizer.from_pretrained(
                str(tokenizer_path),
                trust_remote_code=config.trust_remote_code,
                local_files_only=config.local_files_only,
                use_fast=config.use_fast_tokenizer,
            ),
        )

    def load(
        self, checkpoint: Path, tokenizer_path: Path, config: ModelLoadingConfig
    ) -> ModelBundle:
        # SDKs are optional for acquisition/benchmarks. Auto factories have
        # dynamic return types; cast only at this third-party boundary.
        torch = import_module("torch")
        self._validate_device(torch, config.device)
        transformers = import_module("transformers")
        dtypes = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        tokenizer = self.load_tokenizer(tokenizer_path, config)
        model = (
            cast(
                LoadedModel,
                transformers.AutoModelForCausalLM.from_pretrained(
                    str(checkpoint),
                    torch_dtype=dtypes[config.dtype],
                    trust_remote_code=config.trust_remote_code,
                    local_files_only=config.local_files_only,
                    low_cpu_mem_usage=config.low_cpu_mem_usage,
                    use_safetensors=config.use_safetensors,
                    attn_implementation=config.attention_implementation,
                ),
            )
            .to(config.device)
            .eval()
        )
        return ModelBundle(
            model=model,
            tokenizer=tokenizer,
            checkpoint_path=checkpoint,
            tokenizer_path=tokenizer_path,
            device=config.device,
            dtype=config.dtype,
        )
