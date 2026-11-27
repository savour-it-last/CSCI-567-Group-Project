import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import yaml
from pydantic import ValidationError

from src.models.model_loader import HuggingFaceModelLoader, ModelLoadingConfig
from src.pipeline_runner import ModelLoadingPipelineRunner, PipelineCLI, PipelineRunner


class ModelSDKFixture:
    """Replace only the optional SDK boundary; exercise the real loader/runner."""

    def __init__(self) -> None:
        self.torch = MagicMock()
        self.torch.device.return_value = SimpleNamespace(type="cpu", index=None)
        self.transformers = MagicMock()
        self.model = self.transformers.AutoModelForCausalLM.from_pretrained.return_value
        self.model.to.return_value = self.model
        self.model.eval.return_value = self.model

    def module(self, name: str) -> ModuleType:
        return cast(
            ModuleType, {"torch": self.torch, "transformers": self.transformers}[name]
        )


class ModelLoadingChecks(unittest.TestCase):
    @staticmethod
    def repository() -> Path:
        return Path(__file__).resolve().parents[1]

    def config(self) -> ModelLoadingConfig:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.model_loading is not None
        return config.model_loading

    def test_loader_passes_all_config_choices_and_never_runs_model(self) -> None:
        sdk = ModelSDKFixture()
        config = self.config()
        with patch("src.models.model_loader.import_module", side_effect=sdk.module):
            bundle = HuggingFaceModelLoader().load(
                Path("/checkpoint"), Path("/tokenizer"), config
            )
        self.assertIs(bundle.model, sdk.model)
        self.assertIs(
            bundle.tokenizer,
            sdk.transformers.AutoTokenizer.from_pretrained.return_value,
        )
        sdk.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            "/tokenizer", trust_remote_code=False, local_files_only=True, use_fast=True
        )
        sdk.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            "/checkpoint",
            torch_dtype=sdk.torch.float16,
            trust_remote_code=False,
            local_files_only=True,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            attn_implementation="eager",
        )
        sdk.model.to.assert_called_once_with("cpu")
        sdk.model.eval.assert_called_once_with()
        sdk.model.forward.assert_not_called()
        sdk.model.generate.assert_not_called()
        sdk.torch.cuda.is_available.assert_not_called()

    def test_device_dtype_and_sdk_options_are_config_driven(self) -> None:
        sdk = ModelSDKFixture()
        sdk.torch.device.return_value = SimpleNamespace(type="cuda", index=1)
        sdk.torch.cuda.is_available.return_value = True
        sdk.torch.cuda.device_count.return_value = 2
        config = self.config()
        config.device = "cuda:1"
        config.dtype = "bfloat16"
        config.trust_remote_code = True
        config.local_files_only = False
        config.low_cpu_mem_usage = False
        config.use_fast_tokenizer = False
        config.use_safetensors = False
        config.attention_implementation = "sdpa"
        with patch("src.models.model_loader.import_module", side_effect=sdk.module):
            bundle = HuggingFaceModelLoader().load(
                Path("/checkpoint"), Path("/tokenizer"), config
            )
        kwargs = sdk.transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
        self.assertEqual(
            kwargs,
            {
                "torch_dtype": sdk.torch.bfloat16,
                "trust_remote_code": True,
                "local_files_only": False,
                "low_cpu_mem_usage": False,
                "use_safetensors": False,
                "attn_implementation": "sdpa",
            },
        )
        self.assertFalse(
            sdk.transformers.AutoTokenizer.from_pretrained.call_args.kwargs["use_fast"]
        )
        sdk.model.to.assert_called_once_with("cuda:1")
        self.assertEqual(bundle.dtype, "bfloat16")
        config.device = "mps"
        sdk.torch.device.return_value = SimpleNamespace(type="mps", index=None)
        sdk.torch.backends.mps.is_available.return_value = True
        with patch("src.models.model_loader.import_module", side_effect=sdk.module):
            HuggingFaceModelLoader().load(
                Path("/checkpoint"), Path("/tokenizer"), config
            )
        self.assertEqual(sdk.model.to.call_args.args, ("mps",))

    def test_unavailable_devices_raise_without_fallback(self) -> None:
        for device_type, index in [
            ("cuda", None),
            ("cuda", 3),
            ("mps", None),
            ("meta", None),
        ]:
            sdk = ModelSDKFixture()
            sdk.torch.device.return_value = SimpleNamespace(
                type=device_type, index=index
            )
            sdk.torch.cuda.is_available.return_value = index is not None
            sdk.torch.cuda.device_count.return_value = 1
            sdk.torch.backends.mps.is_available.return_value = False
            config = self.config()
            config.device = device_type if index is None else f"{device_type}:{index}"
            with (
                self.subTest(device=device_type, index=index),
                patch("src.models.model_loader.import_module", side_effect=sdk.module),
                self.assertRaises((RuntimeError, ValueError)),
            ):
                HuggingFaceModelLoader().load(
                    Path("/checkpoint"), Path("/tokenizer"), config
                )
            sdk.transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()
            sdk.model.to.assert_not_called()

    def test_both_model_families_and_full_export_override_share_loader(self) -> None:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        assert config.model_loading is not None
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            config.top_level_path = root
            for name in ["smollm135m", "qwen05b"]:
                config.models[name] = config.models["smollm135m"].model_copy(
                    update={"folder": Path(name)}
                )
                config.run.model = name
                checkpoint = root / config.paths.full_models / name
                checkpoint.mkdir(parents=True)
                sdk = ModelSDKFixture()
                with patch(
                    "src.models.model_loader.import_module", side_effect=sdk.module
                ):
                    bundle = ModelLoadingPipelineRunner(
                        config, HuggingFaceModelLoader()
                    ).run()
                self.assertEqual(bundle.checkpoint_path, checkpoint)
                self.assertEqual(bundle.tokenizer_path, checkpoint)
                self.assertEqual(
                    sdk.transformers.AutoModelForCausalLM.from_pretrained.call_args.args,
                    (str(checkpoint),),
                )
            export = root / "another_full_export"
            export.mkdir()
            config.model_loading.checkpoint_path = Path("another_full_export")
            config.model_loading.tokenizer_path = (
                config.paths.full_models / "smollm135m"
            )
            sdk = ModelSDKFixture()
            with patch("src.models.model_loader.import_module", side_effect=sdk.module):
                bundle = ModelLoadingPipelineRunner(
                    config, HuggingFaceModelLoader()
                ).run()
            self.assertEqual(bundle.checkpoint_path, export)
            self.assertEqual(
                bundle.tokenizer_path, root / config.paths.full_models / "smollm135m"
            )

    def test_missing_paths_serialized_artifacts_and_config_errors_raise(self) -> None:
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        with tempfile.TemporaryDirectory() as temporary:
            config.top_level_path = Path(temporary)
            with patch("src.models.model_loader.import_module") as importer:
                with self.assertRaises(FileNotFoundError):
                    ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
                assert config.model_loading is not None
                artifact = Path(temporary) / "quantized.pt"
                artifact.write_text("synthetic non-HF artifact")
                config.model_loading.checkpoint_path = artifact
                with self.assertRaises(NotADirectoryError):
                    ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
                config.model_loading = None
                with self.assertRaisesRegex(ValueError, "model_loading config"):
                    ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
                importer.assert_not_called()
        for update in [
            {"dtype": "float8"},
            {"device": ""},
            {"attention_implementation": "unknown"},
        ]:
            with self.subTest(update=update), self.assertRaises(ValidationError):
                ModelLoadingConfig.model_validate(
                    {**self.config().model_dump(), **update}
                )

    def test_sdk_failures_propagate(self) -> None:
        sdk = ModelSDKFixture()
        sdk.transformers.AutoModelForCausalLM.from_pretrained.side_effect = (
            RuntimeError("synthetic invalid checkpoint")
        )
        with (
            patch("src.models.model_loader.import_module", side_effect=sdk.module),
            self.assertRaisesRegex(RuntimeError, "synthetic invalid checkpoint"),
        ):
            HuggingFaceModelLoader().load(
                Path("/checkpoint"), Path("/tokenizer"), self.config()
            )
        sdk.model.to.assert_not_called()

    def test_cli_and_optional_import_boundary(self) -> None:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import src.pipeline_runner; assert not {'torch', 'transformers', 'accelerate'}.intersection(sys.modules)",
            ],
            check=True,
        )
        config = PipelineRunner.read_config(
            self.repository() / "configs/acquisition.yaml"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            config.top_level_path = root
            checkpoint = (
                root / config.paths.full_models / config.models[config.run.model].folder
            )
            checkpoint.mkdir(parents=True)
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            sdk = ModelSDKFixture()
            with (
                patch(
                    "sys.argv", ["pipeline", "--config", str(path), "--modules", "load"]
                ),
                patch("src.models.model_loader.import_module", side_effect=sdk.module),
                patch("builtins.print") as printed,
            ):
                PipelineCLI().run()
            self.assertIn("no inference performed", printed.call_args.args[0])
            checkpoint.rmdir()
            failed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.pipeline_runner",
                    "--config",
                    str(path),
                    "--modules",
                    "load",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("FileNotFoundError", failed.stderr)
            self.assertNotIn("No module named", failed.stderr)


if __name__ == "__main__":
    unittest.main()
