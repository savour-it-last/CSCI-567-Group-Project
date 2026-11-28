"""Numerical layout tests; real pretrained E2E runs use the production CLI separately."""

import argparse
from importlib import import_module
from pathlib import Path
from typing import Any

from src.models.config import TopLevelConfig
from src.pipeline_runner import PipelineRunner
from src.pipelines.quantizer_source import QuantizerSourcePipeline
from src.quantizers.omniquant_cpu import OmniQuantCPUConfig, OmniQuantCPUQuantizer


class QwenCPUMathCheck:
    @staticmethod
    def fixture(torch: Any) -> Any:
        # Deliberate small algebra fixture: seven query heads per KV head and an
        # order-76 MLP exercise Qwen's layout without allocating a full checkpoint.
        config = import_module("transformers").Qwen2Config(
            hidden_size=28,
            intermediate_size=76,
            num_hidden_layers=1,
            num_attention_heads=7,
            num_key_value_heads=1,
            vocab_size=64,
            attention_dropout=0.0,
            use_sliding_window=False,
        )
        config._attn_implementation = "eager"
        torch.manual_seed(31)
        model = import_module("transformers").Qwen2ForCausalLM(config).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name.endswith("bias"):
                    parameter.normal_(std=0.1)
        return model

    @staticmethod
    def omniquant(config: TopLevelConfig, torch: Any) -> None:
        assert isinstance(config.quantization, OmniQuantCPUConfig)
        model = QwenCPUMathCheck.fixture(torch)
        inputs = torch.tensor([[2, 3, 4, 5]])
        with torch.inference_mode():
            expected = model(inputs, use_cache=False).logits
        args = OmniQuantCPUQuantizer(config.quantization.settings).arguments(3)
        model.model.layers[0] = import_module(
            "models.int_llama_layer"
        ).QuantLlamaDecoderLayer(model.config, model.model.layers[0], args)
        with torch.inference_mode():
            actual = model(inputs, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        print(
            f"OmniQuant Qwen biased/GQA/RoPE wrapper logits PASS; max error {float((actual - expected).abs().max())}"
        )

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument("--method", choices=["omniquant"], required=True)
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        if config.run.matrix is not None:
            config.quantization = next(
                case.quantization
                for case in config.run.matrix.cases
                if case.quantization is not None
                and case.quantization.method == arguments.method
            )
        QuantizerSourcePipeline.for_config(config).activate()
        torch = import_module("torch")
        self.omniquant(config, torch)


if __name__ == "__main__":
    QwenCPUMathCheck().run()
