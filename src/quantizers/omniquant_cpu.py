import random
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from typing import Any, Literal, cast

from pydantic import BaseModel

from src.models.base import ModelBundle
from src.models.native_quantizer import BaseNativeQuantizer, NativeQuantizationResult
from src.quantizers.omniquant import OmniQuantSettings
from src.utils import ActivationScaleCollector


class OmniQuantCPUConfig(BaseModel):
    method: Literal["omniquant"]
    implementation: Literal["cpu"]
    settings: OmniQuantSettings


class OmniQuantCPUQuantizer(BaseNativeQuantizer):
    REVISION = "feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14"
    PATCH = "omniquant_cpu.patch"
    DEVICE_TYPE = "cpu"

    def __init__(self, settings: OmniQuantSettings) -> None:
        self.settings = settings
        if self.DEVICE_TYPE == "cpu" and not settings.deactivate_amp:
            raise ValueError("CPU OmniQuant requires deactivate_amp: true")
        if settings.source.revision != self.REVISION:
            raise ValueError("Unsupported OmniQuant revision")

    def arguments(self, samples: int) -> SimpleNamespace:
        s = self.settings
        activation = dict(
            n_bits=s.activation_bits,
            per_channel_axes=[],
            symmetric=s.activation_symmetric,
            dynamic_method=s.activation_quantization,
        )
        return SimpleNamespace(
            net="llama",
            nsamples=samples,
            epochs=s.epochs,
            batch_size=s.batch_size,
            deactive_amp=s.deactivate_amp,
            let=s.let,
            lwc=s.lwc,
            aug_loss=s.augmented_loss,
            resume=None,
            alpha=s.alpha,
            let_lr=s.let_lr,
            lwc_lr=s.lwc_lr,
            wd=s.weight_decay,
            real_quant=False,
            weight_quant_params=dict(
                n_bits=s.weight_bits,
                per_channel_axes=[0],
                symmetric=s.weight_symmetric,
                dynamic_method=s.weight_quantization,
                group_size=s.weight_group_size,
                lwc=s.lwc,
                disable_zero_point=False,
            ),
            act_quant_params=activation,
            q_quant_params=activation,
            k_quant_params=activation,
            v_quant_params=activation,
            p_quant_params=dict(n_bits=s.probability_bits, metric="fix0to1"),
        )

    def construct(self, architecture: Any, dtype: Any) -> Any:
        model = import_module("transformers").AutoModelForCausalLM.from_config(
            architecture, torch_dtype=dtype, attn_implementation="eager"
        )
        layer_type = import_module("models.int_llama_layer").QuantLlamaDecoderLayer
        # Sample count does not change module structure; use the configured batch size.
        args = self.arguments(self.settings.batch_size)
        for index, original in enumerate(model.model.layers):
            layer = layer_type(model.config, original, args)
            layer.set_quant_state(False, True)
            model.model.layers[index] = layer
        return model

    def restore_state(self, model: Any, state: dict[str, Any]) -> None:
        torch = import_module("torch")
        current = model.state_dict()
        for key, value in state.items():
            if key in current:
                continue
            parent, name = key.rsplit(".", 1)
            module = model.get_submodule(parent)
            if hasattr(module, name):
                delattr(module, name)
            if "smooth_" in name:
                module.register_parameter(
                    name,
                    torch.nn.Parameter(torch.empty_like(value), requires_grad=False),
                )
            elif name in {"bias", "scales", "zeros"}:
                module.register_buffer(name, torch.empty_like(value))
            else:
                raise ValueError(f"Unrecognized native OmniQuant state: {key}")
        model.load_state_dict(state, strict=True)

    def convert(
        self, bundle: ModelBundle, texts: list[str]
    ) -> NativeQuantizationResult:
        if bundle.device.split(":")[0] != self.DEVICE_TYPE:
            raise ValueError(
                f"OmniQuant implementation requires device: {self.DEVICE_TYPE}"
            )
        torch = import_module("torch")
        model, tokenizer = cast(Any, bundle.model), cast(Any, bundle.tokenizer)
        if (
            model.config.model_type not in {"llama", "qwen2"}
            or model.config._attn_implementation != "eager"
        ):
            raise ValueError(
                "OmniQuant CPU supports SmolLM/Llama and Qwen2 with eager attention"
            )
        if len(texts) % self.settings.batch_size:
            raise ValueError("Calibration count must be divisible by batch_size")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        tokens = tokenizer(
            self.settings.text_separator.join(texts),
            return_tensors="pt",
            add_special_tokens=self.settings.add_special_tokens,
        ).input_ids.to(bundle.device)
        length = self.settings.calibration_max_length
        if tokens.shape[1] < length:
            raise ValueError("Calibration text is shorter than the configured window")
        generator = random.Random(self.settings.seed)
        batches = [
            tokens[:, start : start + length]
            for start in [generator.randint(0, tokens.shape[1] - length) for _ in texts]
        ]
        scales: dict[str, Any] = {}
        hooks = []
        try:
            for name, layer in model.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    hooks.append(
                        layer.register_forward_hook(
                            ActivationScaleCollector(name, scales)
                        )
                    )
            with torch.inference_mode():
                for inputs in batches:
                    model(input_ids=inputs, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        import logging

        wrapper = SimpleNamespace(
            model=model, device=bundle.device, _device=bundle.device, seqlen=length
        )
        import_module("quantize.omniquant").omniquant(
            wrapper,
            self.arguments(len(texts)),
            [(inputs, inputs.clone()) for inputs in batches],
            scales,
            None,
            logging.getLogger(f"omniquant-{self.DEVICE_TYPE}"),
        )
        model.to(bundle.device).eval()
        quant_linear = import_module("quantize.int_linear").QuantLinear
        operators = [
            (name, layer)
            for name, layer in model.named_modules()
            if isinstance(layer, quant_linear)
        ]
        if not operators or any(
            not layer.use_act_quant or layer.use_weight_quant for _, layer in operators
        ):
            raise AssertionError("Missing or inactive OmniQuant operators")
        updated = sum(
            bool((parameter.detach() != self.settings.lwc_initial_value).any())
            for name, parameter in model.named_parameters()
            if "bound_factor" in name
        )
        if not updated:
            raise AssertionError("No OmniQuant clipping parameter changed")
        return NativeQuantizationResult(
            replace(bundle, model=model),
            {"updated_lwc_tensors": updated},
            tuple(name for name, _ in operators),
        )
