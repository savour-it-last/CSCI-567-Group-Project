"""SDK-free CPU backend configuration and early failure checks."""

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from src.factories.quantization_pipelines import QuantizationPipelineFactory
from src.pipeline_runner import PipelineRunner
from src.quantizers.omniquant_cpu import OmniQuantCPUConfig, OmniQuantCPUQuantizer
from src.quantizers.spinquant_cpu import SpinQuantCPUConfig, SpinQuantCPUQuantizer


class CPUQuantizationChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/spinquant_cpu_smoke.yaml"
        )
        assert isinstance(self.config.quantization, SpinQuantCPUConfig)
        self.recipe = self.config.quantization

    def test_omniquant_arguments_use_configured_precision_and_learning_settings(
        self,
    ) -> None:
        config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/omniquant_cpu_smoke.yaml"
        )
        assert isinstance(config.quantization, OmniQuantCPUConfig)
        recipe = config.quantization
        args = OmniQuantCPUQuantizer(recipe.settings).arguments(3)
        self.assertEqual(args.nsamples, 3)
        self.assertEqual(
            args.weight_quant_params["n_bits"], recipe.settings.weight_bits
        )
        self.assertFalse(args.weight_quant_params["symmetric"])
        self.assertTrue(args.act_quant_params["symmetric"])
        self.assertEqual(args.let_lr, recipe.settings.let_lr)
        self.assertFalse(args.real_quant)
        self.assertIsNone(args.resume)

    def test_cpu_implementation_is_explicit_and_paper_symmetry_is_checked(self) -> None:
        self.assertEqual(self.recipe.implementation, "cpu")
        for name, value in (
            ("weight_bits", 2),
            ("activation_bits", 4),
            ("weight_symmetric", True),
            ("activation_symmetric", True),
        ):
            values = self.recipe.model_dump()
            values["settings"][name] = value
            with self.subTest(name=name), self.assertRaises(ValidationError):
                SpinQuantCPUConfig(**values)
        values = self.recipe.model_dump()
        values["implementation"] = "cuda"
        with self.assertRaises(ValidationError):
            SpinQuantCPUConfig(**values)

    def test_cpu_backend_does_not_silently_take_a_cuda_device(self) -> None:
        assert self.config.model_loading is not None
        self.config.model_loading.device = "cuda:0"
        with self.assertRaisesRegex(ValueError, "requires model_loading.device: cpu"):
            QuantizationPipelineFactory.create(self.config)

    def test_unprepared_or_wrong_revision_source_fails_before_model_loading(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            self.recipe.settings.source.path = Path(temporary)
            with self.assertRaisesRegex(ValueError, "Prepare"):
                QuantizationPipelineFactory.create(self.config)
        self.recipe.settings.source.revision = "wrong"
        with self.assertRaisesRegex(ValueError, "revision"):
            SpinQuantCPUQuantizer(self.recipe.settings)


if __name__ == "__main__":
    unittest.main()
