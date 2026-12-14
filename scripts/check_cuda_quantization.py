"""SDK-free CUDA routing and measurement-contract tests; no GPU pass is implied."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from src.factories.quantization_pipelines import QuantizationPipelineFactory
from src.models.quantization import QuantizationRequest
from src.pipeline_runner import PipelineRunner
from src.pipelines.native_quantization import NativeQuantizationPipelineRunner
from src.quantizers.omniquant_cuda import OmniQuantCUDAConfig, OmniQuantCUDAQuantizer
from src.quantizers.spinquant_cuda import SpinQuantCUDAConfig, SpinQuantCUDAQuantizer


class RecordedStep:
    def __init__(self, events: list[str], name: str, value: Any = None) -> None:
        self.events, self.name, self.value = events, name, value

    def __call__(self, *arguments: object) -> Any:
        self.events.append(self.name)
        return self.value


class CUDAQuantizationChecks(unittest.TestCase):
    def test_omniquant_cuda_configs_preserve_upstream_eight_bit_amp_policy(
        self,
    ) -> None:
        import yaml

        root = Path(__file__).resolve().parents[1]
        for name in ("omniquant_cuda_smoke.yaml", "all_quantizers_cuda_smoke.yaml"):
            values = yaml.safe_load((root / "configs" / name).read_text())
            recipes = (
                [case["quantization"] for case in values["run"]["matrix"]["cases"]]
                if values["run"].get("matrix")
                else [values["quantization"]]
            )
            for recipe in recipes:
                if recipe is None or recipe["method"] != "omniquant":
                    continue
                selected = OmniQuantCUDAConfig(**recipe)
                settings = selected.settings
                requires_no_amp = any(
                    8 <= bits < 16
                    for bits in (settings.weight_bits, settings.activation_bits)
                )
                self.assertEqual(settings.deactivate_amp, requires_no_amp)
                arguments = OmniQuantCUDAQuantizer(settings).arguments(
                    settings.batch_size
                )
                self.assertEqual(arguments.deactive_amp, requires_no_amp)

    def setUp(self) -> None:
        self.config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/omniquant_cpu_smoke.yaml"
        )
        assert self.config.quantization is not None
        values = self.config.quantization.model_dump()
        values["implementation"] = "cuda"
        self.config.quantization = OmniQuantCUDAConfig(**values)

    def test_cuda_recipe_routes_to_cuda_source_and_keeps_learning_arguments(
        self,
    ) -> None:
        assert isinstance(self.config.quantization, OmniQuantCUDAConfig)
        backend = OmniQuantCUDAQuantizer(self.config.quantization.settings)
        self.assertEqual(backend.PATCH, "omniquant_cuda.patch")
        self.assertEqual(backend.DEVICE_TYPE, "cuda")
        self.assertEqual(backend.arguments(3).nsamples, 3)
        self.assertEqual(backend.arguments(3).let_lr, backend.settings.let_lr)

    def test_cuda_backend_cannot_silently_run_on_cpu(self) -> None:
        with self.assertRaisesRegex(ValueError, "device: cuda"):
            QuantizationPipelineFactory.create(self.config)

    def test_spinquant_selects_compiled_cuda_patch_and_explicit_training_policy(
        self,
    ) -> None:
        config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/spinquant_cuda_smoke.yaml"
        )
        assert isinstance(config.quantization, SpinQuantCUDAConfig)
        backend = SpinQuantCUDAQuantizer(config.quantization.settings)
        self.assertEqual(backend.PATCH, "spinquant_cuda.patch")
        self.assertEqual(backend.cuda_settings.lr_scheduler, "cosine")
        self.assertEqual(backend.cuda_settings.optimization_autocast, "bfloat16")
        assert config.model_loading is not None
        config.model_loading.device = "cpu"
        with self.assertRaisesRegex(ValueError, "device: cuda"):
            QuantizationPipelineFactory.create(config)

    def test_spinquant_schedule_is_wired_to_config(self) -> None:
        config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/spinquant_cuda_smoke.yaml"
        )
        assert isinstance(config.quantization, SpinQuantCUDAConfig)
        backend = SpinQuantCUDAQuantizer(config.quantization.settings)
        transformers = Mock()
        optimizer = Mock()
        with patch(
            "src.quantizers.spinquant_cuda.import_module", return_value=transformers
        ):
            backend.learning_rate_schedule(optimizer)
        transformers.get_scheduler.assert_called_once_with(
            name=backend.cuda_settings.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=backend.cuda_settings.warmup_steps,
            num_training_steps=backend.settings.optimization_steps,
        )

    def test_cuda_measurement_synchronizes_and_excludes_native_save(self) -> None:
        runner = object.__new__(NativeQuantizationPipelineRunner)
        events: list[str] = []
        runner.calibration = SimpleNamespace(samples=1)  # type: ignore[assignment]
        result = Mock()
        runner.backend = Mock()
        runner.backend.convert.side_effect = RecordedStep(events, "convert", result)
        runner.save = Mock(side_effect=RecordedStep(events, "save"))  # type: ignore[method-assign]
        model = Mock(device="cuda:0")
        model.model.parameters.return_value = [SimpleNamespace(numel=lambda: 12)]
        cuda = SimpleNamespace(
            synchronize=RecordedStep(events, "sync"),
            reset_peak_memory_stats=RecordedStep(events, "reset"),
            max_memory_allocated=RecordedStep(events, "peak", 2048),
        )
        torch = SimpleNamespace(
            cuda=cuda,
            device=lambda name: SimpleNamespace(type="cuda"),
            __version__="test",
        )
        request = QuantizationRequest(
            artifact_path=Path("/a/nonexistent/cuda-test-artifact"),
            calibration_texts=["a record"],
            repetition=0,
        )
        with patch(
            "src.pipelines.native_quantization.import_module", return_value=torch
        ):
            measured = runner.quantize(model, request)
        self.assertEqual(events, ["sync", "reset", "convert", "sync", "peak", "save"])
        self.assertEqual(measured.measurement_device, "cuda:0")
        self.assertEqual(measured.peak_gpu_memory_bytes, 2048)


if __name__ == "__main__":
    unittest.main()
