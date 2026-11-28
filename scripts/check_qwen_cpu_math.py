"""Numerical layout tests; real pretrained E2E runs use the production CLI separately."""

import argparse
from importlib import import_module
from pathlib import Path
from typing import Any

from src.models.config import TopLevelConfig
from src.pipeline_runner import PipelineRunner
from src.pipelines.quantizer_source import QuantizerSourcePipeline
from src.quantizers.omniquant_cpu import OmniQuantCPUConfig, OmniQuantCPUQuantizer
from src.quantizers.omniquant_cuda import OmniQuantCUDAConfig, OmniQuantCUDAQuantizer
from src.quantizers.spinquant_cpu import SpinQuantCPUConfig, SpinQuantCPUQuantizer
from src.quantizers.spinquant_layout import SpinQuantModelLayout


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
        assert isinstance(
            config.quantization, (OmniQuantCPUConfig, OmniQuantCUDAConfig)
        )
        model = QwenCPUMathCheck.fixture(torch)
        inputs = torch.tensor([[2, 3, 4, 5]])
        with torch.inference_mode():
            expected = model(inputs, use_cache=False).logits
        backend = (
            OmniQuantCUDAQuantizer(config.quantization.settings)
            if isinstance(config.quantization, OmniQuantCUDAConfig)
            else OmniQuantCPUQuantizer(config.quantization.settings)
        )
        args = backend.arguments(3)
        model.model.layers[0] = import_module(
            "models.int_llama_layer"
        ).QuantLlamaDecoderLayer(model.config, model.model.layers[0], args)
        with torch.inference_mode():
            actual = model(inputs, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        print(
            f"OmniQuant Qwen biased/GQA/RoPE wrapper logits PASS; max error {float((actual - expected).abs().max())}"
        )

    @staticmethod
    def spinquant(config: TopLevelConfig, torch: Any) -> None:
        assert isinstance(config.quantization, SpinQuantCPUConfig)
        hadamard = import_module("utils.hadamard_utils")
        matrix = hadamard.QwenHadamard.matrix76().double()
        torch.testing.assert_close(
            matrix @ matrix.T, torch.eye(76, dtype=torch.float64) * 76, rtol=0, atol=0
        )
        assert hadamard.get_hadK(4864)[1] == 76
        original = QwenCPUMathCheck.fixture(torch)
        architecture = SpinQuantModelLayout.architecture(original.config)
        model = SpinQuantModelLayout.construct(
            architecture, torch.float32, training=False
        )
        model.load_state_dict(original.state_dict(), strict=True)
        model.eval()
        inputs = torch.tensor([[2, 3, 4, 5]])
        with torch.inference_mode():
            expected, actual = (
                original(inputs, use_cache=False).logits,
                model(inputs, use_cache=False).logits,
            )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        backend = SpinQuantCPUQuantizer(config.quantization.settings)
        args = backend.arguments(weights=False)
        args.a_bits = 16  # Disable quantization only for this rotation-identity test.
        training = SpinQuantModelLayout.construct(
            architecture, torch.float32, training=True
        )
        training.load_state_dict(original.state_dict(), strict=True)
        training = import_module("train_utils.main").prepare_model(args, training)
        training.R1 = torch.nn.ParameterDict(
            {
                "weight": torch.nn.Parameter(
                    hadamard.random_hadamard_matrix(
                        architecture.hidden_size, "cpu"
                    ).float()
                )
            }
        )
        for layer in training.model.layers:
            layer.self_attn.R2 = torch.nn.ParameterDict(
                {
                    "weight": torch.nn.Parameter(
                        hadamard.random_hadamard_matrix(
                            architecture.hidden_size
                            // architecture.num_attention_heads,
                            "cpu",
                        ).float()
                    )
                }
            )
        training.eval()
        rotations = {
            "R1": training.R1.weight.detach(),
            **{
                f"model.layers.{index}.self_attn.R2": layer.self_attn.R2.weight.detach()
                for index, layer in enumerate(training.model.layers)
            },
        }
        folded = SpinQuantModelLayout.construct(
            architecture, torch.float32, training=False
        )
        folded.load_state_dict(original.state_dict(), strict=True)
        args.rotate, args.optimized_rotation_path, args.optimized_rotations = (
            True,
            "in_memory",
            rotations,
        )
        folded = import_module("eval_utils.main").ptq_model(args, folded).eval()
        with torch.inference_mode():
            expected, actual = (
                training(inputs, use_cache=False).logits,
                folded(inputs, use_cache=False).logits,
            )
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
        print(
            f"SpinQuant Qwen adapter, Paley-76 and online/folded biased rotations PASS; max error {float((actual - expected).abs().max())}"
        )

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument(
            "--method", choices=["omniquant", "spinquant"], required=True
        )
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
        if arguments.method == "omniquant":
            self.omniquant(config, torch)
        else:
            self.spinquant(config, torch)


if __name__ == "__main__":
    QwenCPUMathCheck().run()
