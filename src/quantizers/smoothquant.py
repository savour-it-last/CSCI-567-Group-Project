from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, Field, PositiveInt

from src.models.base import LoadedModel, ModelBundle


class SmoothQuantSettings(BaseModel):
    # Paper section 4.1: symmetric W8A8 and W4A8.
    weight_bits: Literal[4, 8]
    activation_bits: Literal[8]
    weight_symmetric: Literal[True]
    activation_symmetric: Literal[True]
    weight_quantization: Literal["per_channel", "per_tensor"]
    activation_quantization: Literal["per_token", "per_tensor"]
    quantize_bmm_input: bool
    alpha: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    calibration_max_length: PositiveInt
    add_special_tokens: bool


class SmoothQuantSource:
    # Build-time pins; runtime YAML never installs or patches packages.
    REVISION = "c61476d728e42ae0d8a35e7e78494edcac3237b5"
    PATCH = "qwen2_w4a8_v2"

    @classmethod
    def validate(cls) -> None:
        build = import_module("smoothquant._project_build")
        if build.REVISION != cls.REVISION or build.PATCH != cls.PATCH:
            raise ValueError(
                "Installed SmoothQuant source/patch differs from the shared image"
            )


class SmoothQuantConfig(BaseModel):
    method: Literal["smoothquant"]
    settings: SmoothQuantSettings


@dataclass(frozen=True)
class SmoothQuantResult:
    bundle: ModelBundle
    converted_layers: tuple[str, ...]


class ActivationScaleCollector:
    """One bound hook per linear layer; no file I/O or retained computation graph."""

    def __init__(self, name: str, scales: dict[str, Any]) -> None:
        self.name, self.scales = name, scales

    def __call__(self, module: object, inputs: tuple[Any, ...], output: object) -> None:
        torch = import_module("torch")
        values = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        current = values.abs().amax(dim=0).float().cpu()
        previous = self.scales.get(self.name)
        self.scales[self.name] = (
            current if previous is None else torch.maximum(previous, current)
        )


class SmoothQuantizer:
    """Upstream smoothing and symmetric W4A8/W8A8 accuracy evaluation."""

    def __init__(self, settings: SmoothQuantSettings) -> None:
        self.settings = settings

    @staticmethod
    def _validate(model: Any) -> None:
        SmoothQuantSource.validate()
        if model.config.model_type not in {"llama", "qwen2"}:
            raise ValueError("SmoothQuant currently supports llama and qwen2 only")
        if model.training:
            raise ValueError("SmoothQuant requires an evaluation-mode full model")
        fake = import_module("smoothquant.fake_quant")
        if any(isinstance(layer, fake.W8A8Linear) for layer in model.modules()):
            raise ValueError("SmoothQuant requires a fresh, unquantized full model")

    def prepare(self, bundle: ModelBundle) -> SmoothQuantResult:
        """Replace layers; restoration loads the saved smoothed state afterwards."""
        model = cast(Any, bundle.model)
        self._validate(model)
        torch = import_module("torch")
        fake = import_module("smoothquant.fake_quant")
        expected = tuple(
            name
            for name, layer in model.named_modules()
            if name.startswith("model.layers.") and isinstance(layer, torch.nn.Linear)
        )
        if not expected:
            raise ValueError("No supported decoder linear layers found")
        quantized = fake.quantize_model(
            model,
            weight_quant=self.settings.weight_quantization,
            act_quant=self.settings.activation_quantization,
            quantize_bmm_input=self.settings.quantize_bmm_input,
            weight_bits=self.settings.weight_bits,
        )
        converted = tuple(
            name
            for name, layer in quantized.named_modules()
            if isinstance(layer, fake.W8A8Linear)
        )
        if set(converted) != set(expected):
            raise ValueError("SmoothQuant did not replace every decoder linear layer")
        if any(
            layer.weight_bits != self.settings.weight_bits
            for layer in quantized.modules()
            if isinstance(layer, fake.W8A8Linear)
        ):
            raise ValueError(
                "SmoothQuant weight width differs from the requested setting"
            )
        # Upstream creates temporary CPU buffers; normalize placement before use.
        quantized.to(device=bundle.device).eval()
        return SmoothQuantResult(
            replace(bundle, model=cast(LoadedModel, quantized)), converted
        )

    def quantize(
        self, bundle: ModelBundle, calibration_texts: list[str]
    ) -> SmoothQuantResult:
        if not calibration_texts or any(not text.strip() for text in calibration_texts):
            raise ValueError("SmoothQuant requires nonblank calibration texts")
        model = cast(Any, bundle.model)
        self._validate(model)
        torch = import_module("torch")
        smooth = import_module("smoothquant.smooth")
        scales: dict[str, Any] = {}
        hooks: list[Any] = []
        try:
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    hooks.append(
                        module.register_forward_hook(
                            ActivationScaleCollector(name, scales)
                        )
                    )
            with torch.inference_mode():
                for text in calibration_texts:
                    inputs = cast(Any, bundle.tokenizer)(
                        text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=self.settings.calibration_max_length,
                        add_special_tokens=self.settings.add_special_tokens,
                    ).to(bundle.device)
                    model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        use_cache=False,
                    )
        finally:
            for hook in hooks:
                hook.remove()
        smooth.smooth_lm(model, scales, alpha=self.settings.alpha)
        return self.prepare(bundle)

    def restore(
        self, bundle: ModelBundle, state: Mapping[str, Any], layers: tuple[str, ...]
    ) -> ModelBundle:
        prepared = self.prepare(bundle)
        if prepared.converted_layers != layers:
            raise ValueError("Saved SmoothQuant layer layout differs from the model")
        cast(Any, prepared.bundle.model).load_state_dict(state, strict=True)
        return prepared.bundle
