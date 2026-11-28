import copy
from importlib import import_module
from typing import Any


class SpinQuantModelLayout:
    """Preserve Qwen2's decoder tensor layout when using upstream rotation classes."""

    @staticmethod
    def architecture(original: Any) -> Any:
        if original.model_type == "qwen2":
            if original.use_sliding_window:
                raise ValueError("SpinQuant Qwen2 adaptation requires full attention")
            values = original.to_dict()
            values.pop("model_type", None)
            values.pop("architectures", None)
            values.update(
                attention_bias=True,
                tie_word_embeddings=False,
                cpu_source_model_type="qwen2",
            )
            architecture = import_module("transformers").LlamaConfig(**values)
            architecture._attn_implementation = original._attn_implementation
        elif original.model_type == "llama":
            architecture = copy.deepcopy(original)
        else:
            raise ValueError("SpinQuant CPU supports SmolLM/Llama and Qwen2")
        architecture.tie_word_embeddings = False
        architecture.use_cache = False
        return architecture

    @staticmethod
    def construct(architecture: Any, dtype: Any, *, training: bool) -> Any:
        module = (
            "train_utils.modeling_llama_quant"
            if training
            else "eval_utils.modeling_llama"
        )
        model = import_module(module).LlamaForCausalLM(architecture).to(dtype=dtype)
        if getattr(architecture, "cpu_source_model_type", None) == "qwen2":
            # Qwen2 has biases on Q/K/V, but not O. Llama's single attention_bias
            # switch otherwise creates an extra O bias and changes the state layout.
            for layer in model.model.layers:
                layer.self_attn.o_proj.bias = None
        return model
