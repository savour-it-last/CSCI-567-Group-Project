"""FP16 evaluation with stable attention; saved quantization state is unchanged."""

from importlib import import_module
from typing import Any, cast

from src.models.base import ModelBundle


def configure_fp16_attention(bundle: ModelBundle) -> None:
    """Validate restored weights and retain all projection/activation quantizers."""
    torch = import_module("torch")
    model = cast(Any, bundle.model)
    invalid = [
        name
        for name, tensor in model.state_dict().items()
        if (name.endswith("weight") or name.endswith("bias"))
        and tensor.is_floating_point()
        and not bool(torch.isfinite(tensor).all().item())
    ]
    if invalid:
        raise ValueError(
            "Non-finite restored weights/biases: "
            + ", ".join(invalid[:8])
            + ". Inspect checkpoint tensors and FP16 conversion; stable attention "
            "cannot repair NaN/Inf weights."
        )

    def query_key_matmul(query: Any, key_transposed: Any) -> Any:
        # QuantLlamaAttention applies its Q/K quantizers BEFORE this function and
        # casts softmax probabilities back to query.dtype AFTER the FP32 scores.
        return torch.matmul(query.float(), key_transposed.float())

    def promote_mask(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
        if mask is None or mask.dtype != torch.float16:
            return args, kwargs
        # FP16 finfo.min is insufficient to mask large, now-finite FP32 QK
        # scores. Preserve causality by widening the additive mask as well.
        widened = mask.float().masked_fill(
            mask == torch.finfo(torch.float16).min, torch.finfo(torch.float32).min
        )
        if "attention_mask" in kwargs:
            kwargs = {**kwargs, "attention_mask": widened}
        else:
            args = (args[0], widened, *args[2:])
        return args, kwargs

    layers = model.model.layers
    for layer in layers:
        attention = layer.self_attn
        if hasattr(attention, "qkt_matmul"):
            attention.qkt_matmul.matmul_func = query_key_matmul
            if not hasattr(attention, "_fp16_mask_hook"):
                attention._fp16_mask_hook = attention.register_forward_pre_hook(
                    promote_mask, with_kwargs=True
                )
        elif not type(attention).__name__.endswith("SdpaAttention"):
            raise ValueError(
                f"Stable FP16 evaluation requires SDPA or OmniQuant Q/K matmul; "
                f"got {type(attention).__name__}"
            )
