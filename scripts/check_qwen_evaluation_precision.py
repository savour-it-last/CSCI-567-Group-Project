"""CPU numerical regression using a tiny real Qwen2 model, no Hub downloads."""

import math
import os
import sys
import unittest
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

from pydantic import ValidationError

from base import TokenUsage
from src.model_runners.likelihood import (
    LikelihoodModelRunner,
    TokenLikelihoodInput,
    TokenScoringSettings,
)
from src.model_runners.stable_attention import configure_fp16_attention
from src.models.base import ModelBundle


class QwenEvaluationPrecisionChecks(unittest.TestCase):
    @staticmethod
    def fixture() -> tuple[Any, TokenLikelihoodInput]:
        import torch

        transformers = import_module("transformers")

        torch.manual_seed(31)
        config = transformers.Qwen2Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            attention_dropout=0.0,
            use_sliding_window=False,
        )
        config._attn_implementation = "eager"
        model = transformers.Qwen2ForCausalLM(config).eval()
        # Keep projections finite while their dot product exceeds FP16 range.
        with torch.no_grad():
            for projection in (
                model.model.layers[0].self_attn.q_proj,
                model.model.layers[0].self_attn.k_proj,
            ):
                projection.weight.zero_()
                projection.bias.fill_(1000)
        request = TokenLikelihoodInput(
            context_tokens=[1, 2],
            continuation_tokens=[3, 4],
            settings=TokenScoringSettings(
                max_input_tokens=16,
                overflow="error",
                log_probability_dtype="float32",
                use_cache=False,
            ),
        )
        return model, request

    def test_fp32_forward_avoids_fp16_eager_attention_overflow(self) -> None:
        model, request = self.fixture()
        runner = LikelihoodModelRunner()
        half = ModelBundle(
            model.half(), MagicMock(), Path("."), Path("."), "cpu", "float16"
        )
        with self.assertRaises(ValidationError):
            runner.run(half, request, TokenUsage())
        full = ModelBundle(
            model.float(), MagicMock(), Path("."), Path("."), "cpu", "float32"
        )
        result = runner.run(full, request, TokenUsage())
        self.assertTrue(math.isfinite(result.log_probability_sum))
        self.assertLessEqual(result.log_probability_sum, 0)
        self.assertEqual(result.scored_tokens, 2)

    @staticmethod
    def sdpa_model(reference: Any) -> Any:
        import torch

        transformers = import_module("transformers")

        config = deepcopy(reference.config)
        model = transformers.AutoModelForCausalLM.from_config(
            config, torch_dtype=torch.float16, attn_implementation="sdpa"
        ).eval()
        model.load_state_dict(reference.state_dict(), strict=True)
        return model

    def test_sdpa_avoids_nan_while_weights_remain_fp16(self) -> None:
        import torch

        reference, request = self.fixture()
        model = self.sdpa_model(reference)
        bundle = ModelBundle(model, MagicMock(), Path("."), Path("."), "cpu", "float16")
        configure_fp16_attention(bundle)
        result = LikelihoodModelRunner().run(bundle, request, TokenUsage())
        self.assertTrue(math.isfinite(result.log_probability_sum))
        self.assertTrue(all(p.dtype == torch.float16 for p in model.parameters()))
        expected = LikelihoodModelRunner().run(
            ModelBundle(reference, MagicMock(), Path("."), Path("."), "cpu", "float32"),
            request,
            TokenUsage(),
        )
        self.assertAlmostEqual(
            result.log_probability_sum, expected.log_probability_sum, delta=0.02
        )

    @unittest.skipUnless(
        os.environ.get("SMOOTHQUANT_TEST_ROOT"),
        "requires pinned patched SmoothQuant source",
    )
    def test_real_smoothquant_fp16_sdpa_and_invalid_weight_detection(self) -> None:
        import torch

        from src.quantizers.smoothquant import SmoothQuantizer, SmoothQuantSettings

        sys.path.insert(0, os.environ["SMOOTHQUANT_TEST_ROOT"])
        self.addCleanup(sys.path.pop, 0)
        reference, request = self.fixture()
        for bits in (8, 4):
            with self.subTest(weight_bits=bits):
                model = self.sdpa_model(reference)
                settings = SmoothQuantSettings(
                    weight_bits=bits,
                    activation_bits=8,
                    weight_symmetric=True,
                    activation_symmetric=True,
                    weight_quantization="per_channel",
                    activation_quantization="per_token",
                    quantize_bmm_input=True,
                    alpha=0.5,
                    calibration_max_length=16,
                    add_special_tokens=False,
                )
                transformers = import_module("transformers")

                tokenizer = MagicMock(
                    return_value=transformers.BatchEncoding(
                        {
                            "input_ids": torch.tensor([[1, 2, 3, 4]]),
                            "attention_mask": torch.ones((1, 4), dtype=torch.long),
                        }
                    )
                )
                original = ModelBundle(
                    model, tokenizer, Path("."), Path("."), "cpu", "float16"
                )
                # Eager attention poisons the calibration scales before any
                # smoothing. Reject it without modifying the finite weights.
                eager = deepcopy(reference).half()
                with self.assertRaisesRegex(
                    ValueError, "Non-finite SmoothQuant calibration scales"
                ):
                    SmoothQuantizer(settings).quantize(
                        ModelBundle(
                            eager, tokenizer, Path("."), Path("."), "cpu", "float16"
                        ),
                        ["calibration text"],
                    )
                self.assertTrue(
                    all(torch.isfinite(p).all() for p in eager.parameters())
                )
                self.assertTrue(all(not m._forward_hooks for m in eager.modules()))
                prepared = (
                    SmoothQuantizer(settings)
                    .quantize(original, ["calibration text"])
                    .bundle
                )
                state = {
                    name: tensor.clone()
                    for name, tensor in cast(Any, prepared.model).state_dict().items()
                }
                restored = SmoothQuantizer(settings).restore(
                    ModelBundle(
                        self.sdpa_model(reference),
                        MagicMock(),
                        Path("."),
                        Path("."),
                        "cpu",
                        "float16",
                    ),
                    state,
                    tuple(
                        name
                        for name, module in model.named_modules()
                        if hasattr(module, "weight_bits")
                    ),
                )
                configure_fp16_attention(restored)
                result = LikelihoodModelRunner().run(restored, request, TokenUsage())
                self.assertTrue(math.isfinite(result.log_probability_sum))
                self.assertTrue(
                    all(
                        t.dtype == torch.float16
                        for n, t in cast(Any, restored.model).state_dict().items()
                        if n.endswith("weight")
                    )
                )
                first = next(
                    module
                    for module in cast(Any, restored.model).modules()
                    if hasattr(module, "weight_bits")
                )
                with torch.no_grad():
                    first.weight[0, 0] = float("nan")
                with self.assertRaisesRegex(ValueError, "Non-finite restored weights"):
                    configure_fp16_attention(restored)

    def test_custom_qk_hook_preserves_fp16_and_strong_causal_mask(self) -> None:
        import torch

        class Matmul(torch.nn.Module):
            matmul_func = staticmethod(torch.matmul)

            def forward(self, q: Any, k: Any) -> Any:
                return self.matmul_func(q, k)

        class Attention(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkt_matmul = Matmul()

            def forward(self, hidden: Any, attention_mask: Any = None) -> Any:
                scores = self.qkt_matmul(hidden, hidden.transpose(-1, -2))
                return (scores + attention_mask).softmax(-1).to(hidden.dtype)

        class Layer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = Attention()

        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([Layer()])
        bundle = ModelBundle(model, MagicMock(), Path("."), Path("."), "cpu", "float16")
        configure_fp16_attention(bundle)
        attention = cast(Any, model.model.layers[0].self_attn)
        q = torch.full((1, 1, 2, 4), 1000.0, dtype=torch.float16)
        mask = torch.zeros((1, 1, 2, 2), dtype=torch.float16)
        mask[..., 0, 1] = torch.finfo(torch.float16).min
        result = attention(q, attention_mask=mask)
        self.assertTrue(torch.isfinite(result).all().item())
        self.assertEqual(result.dtype, torch.float16)
        self.assertEqual(result[0, 0, 0, 1].item(), 0.0)

    @unittest.skipUnless(
        os.environ.get("OMNIQUANT_TEST_ROOT"),
        "requires pinned patched OmniQuant source",
    )
    def test_real_omniquant_keeps_activation_quantizers_in_fp16(self) -> None:
        import torch

        from src.pipeline_runner import PipelineRunner
        from src.quantizers.omniquant_cpu import (
            OmniQuantCPUConfig,
            OmniQuantCPUQuantizer,
        )

        sys.path.insert(0, os.environ["OMNIQUANT_TEST_ROOT"])
        self.addCleanup(sys.path.pop, 0)
        config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1]
            / "configs/qwen_omniquant_cpu_smoke.yaml"
        )
        reference, request = self.fixture()
        assert config.run.matrix is not None
        recipe = next(
            case.quantization
            for case in config.run.matrix.cases
            if case.quantization is not None
            and case.quantization.method == "omniquant"
            and case.quantization.settings.weight_bits == 8
        )
        assert isinstance(recipe, OmniQuantCPUConfig)
        backend = OmniQuantCPUQuantizer(recipe.settings)
        model = backend.construct(deepcopy(reference.config), torch.float16).eval()
        bundle = ModelBundle(model, MagicMock(), Path("."), Path("."), "cpu", "float16")
        attention = model.model.layers[0].self_attn
        quantizer = attention.qkt_matmul
        with torch.no_grad():
            for projection in (attention.q_proj, attention.k_proj):
                projection.weight.zero_()
                projection.bias.fill_(1000)
        with self.assertRaises(ValidationError):
            LikelihoodModelRunner().run(bundle, request, TokenUsage())
        configure_fp16_attention(bundle)
        self.assertIs(attention.qkt_matmul, quantizer)
        self.assertTrue(quantizer.use_act_quant)
        result = LikelihoodModelRunner().run(bundle, request, TokenUsage())
        self.assertTrue(math.isfinite(result.log_probability_sum))
        # OmniQuant keeps learned clipping parameters in FP32 independently of
        # the model's projection/norm weights and biases.
        self.assertTrue(
            all(
                p.dtype == torch.float16
                for name, p in model.named_parameters()
                if name.endswith("weight") or name.endswith("bias")
            )
        )


if __name__ == "__main__":
    unittest.main()
