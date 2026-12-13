"""CPU numerical regression using a tiny real Qwen2 model, no Hub downloads."""

import math
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from pydantic import ValidationError

from base import TokenUsage
from src.model_runners.likelihood import (
    LikelihoodModelRunner,
    TokenLikelihoodInput,
    TokenScoringSettings,
)
from src.models.base import ModelBundle


class QwenEvaluationPrecisionChecks(unittest.TestCase):
    def test_fp32_forward_avoids_fp16_eager_attention_overflow(self) -> None:
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(31)
        config = Qwen2Config(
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
        model = Qwen2ForCausalLM(config).eval()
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


if __name__ == "__main__":
    unittest.main()
