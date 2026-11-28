import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import yaml
from pydantic import ValidationError

from src.models.base import ModelBundle
from src.models.quantization import QuantizationRequest
from src.pipeline_runner import ModelLoadingPipelineRunner, PipelineRunner
from src.pipelines.quantization import SmoothQuantArtifact, SmoothQuantPipelineRunner
from src.quantizers.smoothquant import (
    SmoothQuantConfig,
    SmoothQuantizer,
    SmoothQuantResult,
    SmoothQuantSource,
)


class LinearFixture:
    def __init__(self) -> None:
        self.hook = MagicMock()

    def register_forward_hook(self, hook: object) -> MagicMock:
        return self.hook


class SmoothQuantChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
        )
        self.config.top_level_path = self.root
        assert isinstance(self.config.quantization, SmoothQuantConfig)
        self.settings = self.config.quantization.settings

    def test_widths_and_numeric_settings_are_validated(self) -> None:
        for field, value in (
            ("weight_bits", 2),
            ("activation_bits", 16),
            ("alpha", float("nan")),
            ("alpha", 1.1),
            ("calibration_max_length", 0),
        ):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                type(self.settings).model_validate(
                    {**self.settings.model_dump(), field: value}
                )

    def test_one_calibration_config_and_recipe_changes_affect_resume(self) -> None:
        runner = SmoothQuantPipelineRunner(self.config)
        self.assertEqual(runner.calibration.samples, 512)
        assert self.config.model_loading is not None
        full = ModelLoadingPipelineRunner.signature(self.config)
        self.config.model_loading.quantized_path = Path("quantized")
        before = ModelLoadingPipelineRunner.signature(self.config)
        self.settings.alpha = 0.6
        after = ModelLoadingPipelineRunner.signature(self.config)
        self.assertNotEqual(before, after)
        self.assertNotIn("quantization", full)
        assert self.config.experiments.quantization_cost is not None
        self.config.experiments.quantization_cost.execution.calibration_record_limit = (
            None
        )
        with self.assertRaisesRegex(ValueError, "fixed nonblank"):
            SmoothQuantPipelineRunner(self.config)

    def test_existing_artifact_skips_acquisition_and_quantization(self) -> None:
        assert self.config.model_loading is not None
        destination = self.root / "quantized"
        destination.mkdir()
        self.config.model_loading.quantized_path = destination
        with (
            patch.object(PipelineRunner, "download_model") as download,
            patch.object(SmoothQuantPipelineRunner, "quantize") as quantize,
            self.assertLogs(level="WARNING"),
        ):
            self.assertEqual(
                SmoothQuantPipelineRunner(self.config).ensure(), destination
            )
        download.assert_not_called()
        quantize.assert_not_called()
        # Reuse does not silently accept an incomplete folder when actually loading.
        with self.assertRaises(FileNotFoundError):
            SmoothQuantPipelineRunner(self.config).load(destination)

    def test_calibration_failure_removes_hooks_and_propagates(self) -> None:
        linear = LinearFixture()
        model = MagicMock(side_effect=RuntimeError("calibration failed"))
        model.named_modules.return_value = [("model.layers.0.q_proj", linear)]
        tokenizer = MagicMock()
        fake_torch = SimpleNamespace(
            nn=SimpleNamespace(Linear=LinearFixture), inference_mode=nullcontext
        )
        bundle = ModelBundle(model, tokenizer, self.root, self.root, "cpu", "float32")
        with (
            patch.object(SmoothQuantizer, "_validate"),
            patch("src.quantizers.smoothquant.import_module", return_value=fake_torch),
            self.assertRaisesRegex(RuntimeError, "calibration failed"),
        ):
            SmoothQuantizer(self.settings).quantize(bundle, ["water"])
        linear.hook.remove.assert_called_once()

    def test_unsupported_or_already_quantized_models_raise(self) -> None:
        model = MagicMock()
        model.config.model_type = "unsupported"
        with (
            patch.object(SmoothQuantSource, "validate"),
            self.assertRaisesRegex(ValueError, "supports"),
        ):
            SmoothQuantizer._validate(model)
        model.config.model_type, model.training = "llama", False
        class_type = type("Quantized", (), {})
        model.modules.return_value = [class_type()]
        with (
            patch.object(SmoothQuantSource, "validate"),
            patch(
                "src.quantizers.smoothquant.import_module",
                return_value=SimpleNamespace(W8A8Linear=class_type),
            ),
            self.assertRaisesRegex(ValueError, "fresh"),
        ):
            SmoothQuantizer._validate(model)

    def test_noop_upstream_conversion_cannot_be_saved_as_quantized(self) -> None:
        model = MagicMock()
        model.named_modules.return_value = [("model.layers.0.q_proj", LinearFixture())]
        fake = SimpleNamespace(
            W8A8Linear=type("Quantized", (), {}),
            quantize_model=MagicMock(return_value=model),
        )
        modules: dict[str, Any] = {
            "torch": SimpleNamespace(nn=SimpleNamespace(Linear=LinearFixture)),
            "smoothquant.fake_quant": fake,
        }
        bundle = ModelBundle(model, MagicMock(), self.root, self.root, "cpu", "float32")
        with (
            patch.object(SmoothQuantizer, "_validate"),
            patch(
                "src.quantizers.smoothquant.import_module",
                side_effect=modules.__getitem__,
            ),
            self.assertRaisesRegex(ValueError, "every decoder"),
        ):
            SmoothQuantizer(self.settings).prepare(bundle)

    def test_failed_native_save_leaves_no_published_artifact(self) -> None:
        runner = SmoothQuantPipelineRunner(self.config)
        model = MagicMock()
        bundle = ModelBundle(model, MagicMock(), self.root, self.root, "cpu", "float32")
        result = SmoothQuantResult(bundle, ("model.layers.0.q_proj",))
        destination = self.root / "artifact"
        with (
            patch(
                "src.pipelines.quantization.import_module",
                return_value=SimpleNamespace(
                    save=MagicMock(side_effect=OSError("disk full"))
                ),
            ),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            runner.save(result, destination, 100)
        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".smoothquant-*")), [])
        destination.mkdir()
        with self.assertRaises(FileExistsError):
            runner.save(result, destination, 100)

    def test_wrong_saved_recipe_is_rejected_before_model_allocation(self) -> None:
        runner = SmoothQuantPipelineRunner(self.config)
        selected = self.config.models[self.config.run.model]
        manifest = SmoothQuantArtifact(
            source_revision=SmoothQuantSource.REVISION,
            compatibility_patch=SmoothQuantSource.PATCH,
            model_source=selected.source,
            model_revision=selected.revision,
            settings=self.settings.model_copy(),
            calibration=runner.calibration,
            converted_layers=("model.layers.0.q_proj",),
            torch_version="synthetic",
            transformers_version="synthetic",
            parameter_count=100,
        )
        manifest.settings.alpha = 0.6
        artifact = self.root / "artifact"
        artifact.mkdir()
        (artifact / runner.MANIFEST).write_text(
            yaml.safe_dump(manifest.model_dump(mode="json"))
        )
        with (
            patch("src.pipelines.quantization.import_module") as sdk,
            self.assertRaisesRegex(ValueError, "recipe or model"),
        ):
            runner.load(artifact)
        sdk.assert_not_called()

    def test_cuda_cost_uses_actual_device_and_includes_calibration_conversion(
        self,
    ) -> None:
        runner = SmoothQuantPipelineRunner(self.config)
        model = MagicMock()
        model.parameters.return_value = [
            SimpleNamespace(numel=MagicMock(return_value=100))
        ]
        bundle = ModelBundle(
            model, MagicMock(), self.root, self.root, "cuda:1", "float16"
        )
        fake_torch = MagicMock()
        fake_torch.__version__ = "synthetic"
        device = SimpleNamespace(type="cuda")
        fake_torch.device.return_value = device
        fake_torch.cuda.max_memory_allocated.return_value = 1234
        request = QuantizationRequest(
            repetition=0,
            artifact_path=self.root / "artifact",
            calibration_texts=["water " * 12] * runner.calibration.samples,
        )
        result = SmoothQuantResult(bundle, ("model.layers.0.q_proj",))
        with (
            patch("src.pipelines.quantization.import_module", return_value=fake_torch),
            patch("src.pipelines.quantization.perf_counter", side_effect=[10.0, 12.5]),
            patch.object(SmoothQuantizer, "quantize", return_value=result) as quantize,
            patch.object(runner, "save") as save,
        ):
            measured = runner.quantize(bundle, request)
        self.assertEqual(measured.elapsed_seconds, 2.5)
        self.assertEqual(measured.peak_gpu_memory_bytes, 1234)
        self.assertEqual(measured.measurement_device, "cuda:1")
        self.assertEqual(measured.measurement_scope, "in_process")
        self.assertEqual(fake_torch.cuda.synchronize.call_count, 2)
        fake_torch.cuda.reset_peak_memory_stats.assert_called_once_with(device)
        fake_torch.cuda.max_memory_allocated.assert_called_once_with(device)
        quantize.assert_called_once_with(bundle, request.calibration_texts)
        save.assert_called_once_with(result, request.artifact_path, 100)

    def test_wrong_installed_source_is_rejected(self) -> None:
        with (
            patch(
                "src.quantizers.smoothquant.import_module",
                return_value=SimpleNamespace(
                    REVISION="wrong", PATCH=SmoothQuantSource.PATCH
                ),
            ),
            self.assertRaisesRegex(ValueError, "source/patch"),
        ):
            SmoothQuantSource.validate()


if __name__ == "__main__":
    unittest.main()
