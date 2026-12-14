"""Configuration checks, tiny CPU regression, and opt-in full-input GPU check."""

import csv
import hashlib
import math
import os
import subprocess
import sys
import unittest
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import yaml

from base import TokenUsage
from src.model_runners.likelihood import (
    LikelihoodModelRunner,
    TokenLikelihoodInput,
    TokenScoringSettings,
)
from src.models.base import ModelBundle
from src.pipeline_runner import ModelLoadingPipelineRunner, PipelineRunner
from src.quantizers.smoothquant import SmoothQuantConfig, SmoothQuantizer


class SmoothQuantSDPAChecks(unittest.TestCase):
    repository = Path(__file__).resolve().parents[1]
    quantized_config = repository / "configs/smollm360_perplexity_sdpa.yaml"
    baseline_config = repository / "configs/smollm360_perplexity_sdpa_baseline.yaml"

    def test_retry_preserves_quantization_and_scoring_with_matched_baseline(
        self,
    ) -> None:
        config = PipelineRunner.read_config(self.quantized_config)
        baseline = PipelineRunner.read_config(self.baseline_config)
        self.assertEqual(config.run.modules, ["experiment_perplexity", "perplexity"])
        self.assertEqual(config.run.modules, baseline.run.modules)
        self.assertEqual(config.models, baseline.models)
        self.assertEqual(config.datasets, baseline.datasets)
        self.assertIsInstance(config.quantization, SmoothQuantConfig)
        assert isinstance(config.quantization, SmoothQuantConfig)
        original = PipelineRunner.read_config(
            self.repository / "configs/acquisition.yaml"
        )
        assert isinstance(original.quantization, SmoothQuantConfig)
        self.assertEqual(config.quantization.settings, original.quantization.settings)
        assert config.model_loading is not None and baseline.model_loading is not None
        self.assertEqual(config.model_loading.dtype, "float16")
        self.assertEqual(config.model_loading.attention_implementation, "sdpa")
        self.assertIsNotNone(config.model_loading.quantized_path)
        self.assertEqual(
            baseline.model_loading,
            config.model_loading.model_copy(update={"quantized_path": None}),
        )
        self.assertIsNone(baseline.quantization)
        execution = config.experiments.perplexity.execution
        control = baseline.experiments.perplexity.execution
        assert execution is not None and control is not None
        self.assertEqual(control, execution.model_copy(update={"variant": "fp16"}))
        self.assertEqual(execution.window_tokens, 2048)
        self.assertEqual(execution.scoring.log_probability_dtype, "float32")
        self.assertIsNone(execution.record_limit)
        self.assertEqual(execution.remainder, "drop")
        self.assertNotEqual(config.top_level_path, baseline.top_level_path)
        assert config.experiments.quantization_cost is not None
        self.assertEqual(
            config.experiments.quantization_cost.execution.calibration_record_limit, 128
        )

    def test_attention_change_cannot_resume_old_eager_rows(self) -> None:
        config = PipelineRunner.read_config(self.quantized_config)
        before = ModelLoadingPipelineRunner.signature(config)
        assert config.model_loading is not None
        config.model_loading.attention_implementation = "eager"
        self.assertNotEqual(before, ModelLoadingPipelineRunner.signature(config))

    @unittest.skipUnless(
        os.environ.get("SMOOTHQUANT_TEST_ROOT"),
        "requires pinned patched SmoothQuant and the Torch runtime",
    )
    def test_tiny_llama_sdpa_restore_preserves_fp16_state_and_quantizers(self) -> None:
        import torch
        from pydantic import ValidationError

        transformers = import_module("transformers")

        sys.path.insert(0, os.environ["SMOOTHQUANT_TEST_ROOT"])
        self.addCleanup(sys.path.pop, 0)
        torch.manual_seed(31)
        architecture = transformers.LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            attention_bias=True,
        )
        eager: Any = transformers.AutoModelForCausalLM.from_config(
            architecture, torch_dtype=torch.float16, attn_implementation="eager"
        ).eval()
        with torch.no_grad():
            for projection in (
                eager.model.layers[0].self_attn.q_proj,
                eager.model.layers[0].self_attn.k_proj,
            ):
                projection.weight.zero_()
                projection.bias.fill_(1000)
        config = PipelineRunner.read_config(self.quantized_config)
        assert isinstance(config.quantization, SmoothQuantConfig)
        quantizer = SmoothQuantizer(config.quantization.settings)
        prepared = quantizer.prepare(
            ModelBundle(eager, MagicMock(), Path("."), Path("."), "cpu", "float16")
        )
        state = {name: tensor.clone() for name, tensor in eager.state_dict().items()}
        self.assertTrue(all(torch.isfinite(tensor).all() for tensor in state.values()))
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
        # This is a small attention-range regression, not a reproduction of the
        # real checkpoint's MLP overflow. The opt-in test covers that actual input.
        with self.assertRaises(ValidationError):
            LikelihoodModelRunner().run(prepared.bundle, request, TokenUsage())
        stable: Any = transformers.AutoModelForCausalLM.from_config(
            deepcopy(architecture),
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        ).eval()
        restored = quantizer.restore(
            ModelBundle(stable, MagicMock(), Path("."), Path("."), "cpu", "float16"),
            state,
            prepared.converted_layers,
        )
        result = LikelihoodModelRunner().run(restored, request, TokenUsage())
        self.assertTrue(math.isfinite(result.log_probability_sum))
        self.assertEqual(result.scored_tokens, len(request.continuation_tokens))
        for name, tensor in stable.state_dict().items():
            self.assertEqual(tensor.dtype, torch.float16)
            self.assertTrue(torch.equal(tensor, state[name]))
        converted = [
            layer for layer in stable.modules() if hasattr(layer, "weight_bits")
        ]
        self.assertEqual(len(converted), len(prepared.converted_layers))
        self.assertTrue(all(layer.weight_bits == 8 for layer in converted))
        self.assertTrue(all(layer.act_quant_name == "per_token" for layer in converted))

    @unittest.skipUnless(
        os.environ.get("SMOLLM360_TEST_OUTPUT"),
        "opt-in GPU check needs existing /data checkpoints and WikiText2",
    )
    def test_real_saved_checkpoint_and_baseline_full_perplexity_pipeline(self) -> None:
        output = Path(os.environ["SMOLLM360_TEST_OUTPUT"])
        output.mkdir(parents=True, exist_ok=False)
        configs = {
            "baseline": PipelineRunner.read_config(self.baseline_config),
            "quantized": PipelineRunner.read_config(self.quantized_config),
        }
        loading = configs["quantized"].model_loading
        assert loading is not None and loading.quantized_path is not None
        checkpoint = loading.quantized_path / "model.pt"
        with checkpoint.open("rb") as stream:
            original_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        for name, config in configs.items():
            config.top_level_path = output / name
            config_path = output / f"{name}.yaml"
            config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.pipeline_runner",
                    "--config",
                    str(config_path),
                ],
                cwd=self.repository,
                capture_output=True,
                text=True,
                check=False,
            )
            (output / f"{name}.log").write_text(result.stdout + result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with (config.top_level_path / "experiment.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            settings = config.experiments.perplexity.execution
            assert settings is not None
            expected_windows = int(rows[0]["corpus_tokens"]) // settings.window_tokens
            self.assertEqual(len(rows), expected_windows)
            self.assertIn("tokens:49152:51200", {row["call_id"] for row in rows})
            self.assertTrue(all(math.isfinite(float(row["nll_sum"])) for row in rows))
            self.assertEqual(len({row["call_id"] for row in rows}), expected_windows)
            with (config.top_level_path / "summary.csv").open(newline="") as stream:
                summary = next(csv.DictReader(stream))
            self.assertEqual(int(summary["windows"]), expected_windows)
            self.assertTrue(math.isfinite(float(summary["perplexity"])))
        with checkpoint.open("rb") as stream:
            self.assertEqual(
                original_hash, hashlib.file_digest(stream, "sha256").hexdigest()
            )


if __name__ == "__main__":
    unittest.main()
