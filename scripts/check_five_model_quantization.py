"""Offline batch planning, checkpoint reuse, and interrupted-download checks."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from scripts.quantize_five_models import (
    METHODS,
    MODEL_IDS,
    REPOSITORY,
    WEIGHT_BITS,
    Settings,
    artifact_exists,
    case_config,
    ensure_model,
    main,
    request_identity,
    resolve_revision,
    run_case,
    save_json,
)
from src.models.config import TopLevelConfig
from src.pipeline_runner import PipelineRunner
from src.pipelines.quantization import SmoothQuantCalibration


class FiveModelQuantizationChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.template = PipelineRunner.read_config(
            REPOSITORY / "configs/all_quantizers_cuda_smoke.yaml"
        )
        self.settings = Settings(self.root)

    def config(self, method: str = "smoothquant") -> TopLevelConfig:
        return case_config(
            self.template, self.settings, "smollm2_135m", "a" * 40, method, 8
        )

    @staticmethod
    def publish(config: TopLevelConfig) -> None:
        assert config.model_loading is not None
        assert config.model_loading.quantized_path is not None
        assert config.quantization is not None
        folder = config.top_level_path / config.model_loading.quantized_path
        folder.mkdir(parents=True)
        selected = config.models[config.run.model]
        cost = config.experiments.quantization_cost
        assert cost is not None and cost.execution.calibration_record_limit is not None
        calibration = SmoothQuantCalibration(
            dataset=cost.dataset,
            split=cost.split,
            text_column=cost.text_column,
            samples=cost.execution.calibration_record_limit,
            minimum_text_characters=cost.execution.minimum_text_characters,
            shuffle_seed=cost.execution.calibration_shuffle_seed,
            dataset_source=config.datasets[cost.dataset],
        )
        manifest = {
            "model_source": selected.source,
            "model_revision": selected.revision,
            "recipe": config.quantization.model_dump(mode="json"),
            "settings": config.quantization.settings.model_dump(mode="json"),
            "calibration": calibration.model_dump(mode="json"),
        }
        (folder / "artifact.yaml").write_text(yaml.safe_dump(manifest))
        (folder / "model.pt").write_bytes(b"test fixture; not Torch weights")
        (folder / "config.json").write_text("{}")
        (folder / "tokenizer_config.json").write_text("{}")

    def test_all_30_cases_have_unique_artifacts_and_exact_requested_models(
        self,
    ) -> None:
        paths = set()
        for key in MODEL_IDS:
            for method in METHODS:
                for bits in WEIGHT_BITS:
                    config = case_config(
                        self.template, self.settings, key, "a" * 40, method, bits
                    )
                    assert config.model_loading is not None
                    assert config.quantization is not None
                    cost = config.experiments.quantization_cost
                    assert cost is not None
                    paths.add(config.model_loading.quantized_path)
                    self.assertEqual(config.models[key].source, MODEL_IDS[key])
                    self.assertEqual(
                        config.run.modules, ["prepare_quantizer", "quantize"]
                    )
                    self.assertIsNone(config.run.matrix)
                    self.assertIsNone(config.benchmarks)
                    self.assertEqual(config.quantization.settings.weight_bits, bits)
                    self.assertEqual(cost.execution.repetitions, 1)
                    self.assertEqual(cost.execution.calibration_record_limit, 128)
                    self.assertEqual(
                        config.quantization.settings.calibration_max_length, 512
                    )
        self.assertEqual(len(paths), 30)
        self.assertEqual(sum("SmolLM2-" in repo for repo in MODEL_IDS.values()), 3)

    def test_qwen15b_smoothquant_calibrates_with_fp16_sdpa(self) -> None:
        for bits in WEIGHT_BITS:
            config = case_config(
                self.template,
                self.settings,
                "qwen25_15b",
                "a" * 40,
                "smoothquant",
                bits,
            )
            assert config.model_loading is not None
            self.assertEqual(config.model_loading.dtype, "float16")
            self.assertEqual(config.model_loading.attention_implementation, "sdpa")

    def test_plan_is_offline_and_does_not_create_output(self) -> None:
        output = self.root / "must_not_exist"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.quantize_five_models",
                "--output-root",
                str(output),
                "--plan",
            ],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(len(result.stdout.splitlines()), 30)
        self.assertFalse(output.exists())

    def test_hub_revision_is_locked_after_first_lookup(self) -> None:
        with patch(
            "huggingface_hub.HfApi.model_info",
            return_value=SimpleNamespace(sha="b" * 40),
        ) as info:
            self.assertEqual(resolve_revision("smollm2_135m", self.root), "b" * 40)
            self.assertEqual(resolve_revision("smollm2_135m", self.root), "b" * 40)
        info.assert_called_once_with(MODEL_IDS["smollm2_135m"], revision="main")

    def test_fp32_retry_changes_only_omniquant_precision_and_rates(self) -> None:
        settings = replace(
            self.settings,
            omniquant_dtype="float32",
            omniquant_let_lr=0.0005,
            omniquant_lwc_lr=0.001,
        )
        for method in METHODS:
            config = case_config(
                self.template, settings, "qwen25_15b", "a" * 40, method, 8
            )
            assert config.model_loading is not None
            assert config.quantization is not None
            if config.quantization.method == "omniquant":
                self.assertEqual(config.model_loading.dtype, "float32")
                self.assertEqual(config.quantization.settings.let_lr, 0.0005)
                self.assertEqual(config.quantization.settings.lwc_lr, 0.001)
                self.assertTrue(config.quantization.settings.deactivate_amp)
            else:
                self.assertEqual(config.model_loading.dtype, "float16")

    def test_retry_reuses_shared_model_and_revision_without_downloading(self) -> None:
        inputs = self.root / "original_run"
        retry = self.root / "retry"
        settings = replace(self.settings, output=retry, inputs=inputs)
        config = case_config(
            self.template, settings, "qwen25_15b", "a" * 40, "omniquant", 8
        )
        model = config.models["qwen25_15b"]
        destination = inputs / "full_models/qwen25_15b"
        save_json(
            destination / "download_complete.json",
            {"source": model.source, "revision": model.revision},
        )
        save_json(
            inputs / "model_revisions.json",
            {"qwen25_15b": {"source": model.source, "revision": model.revision}},
        )
        with (
            patch("src.models.model_downloader.ModelDownloader.download") as download,
            patch("huggingface_hub.HfApi.model_info") as hub,
        ):
            self.assertEqual(
                resolve_revision("qwen25_15b", inputs, read_only=True), "a" * 40
            )
            ensure_model(config)
            with self.assertRaisesRegex(ValueError, "No locked revision"):
                resolve_revision("smollm2_135m", inputs, read_only=True)
        download.assert_not_called()
        hub.assert_not_called()
        self.assertEqual(config.paths.datasets, inputs / "datasets")
        assert config.model_loading is not None
        self.assertEqual(config.model_loading.checkpoint_path, destination)
        self.assertEqual(config.top_level_path, retry)
        self.assertFalse(retry.exists())

    def test_learning_rate_flags_reject_nonfinite_or_nonpositive_values(self) -> None:
        for rate in ("0", "-0.1", "nan", "inf"):
            with (
                self.subTest(rate=rate),
                patch.object(
                    sys,
                    "argv",
                    [
                        "quantize_five_models",
                        "--output-root",
                        str(self.root / "unused"),
                        "--omniquant-let-lr",
                        rate,
                        "--plan",
                    ],
                ),
            ):
                with self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, 2)

    def test_failed_plan_does_not_create_output(self) -> None:
        output = self.root / "must_not_exist"
        arguments = ["quantize_five_models", "--output-root", str(output), "--plan"]
        with (
            patch.object(sys, "argv", arguments),
            patch(
                "scripts.quantize_five_models.case_config",
                side_effect=ValueError("invalid"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "invalid"):
                main()
        self.assertFalse(output.exists())

    def test_checkpoint_with_different_calibration_is_rejected(self) -> None:
        config = self.config()
        self.publish(config)
        cost = config.experiments.quantization_cost
        assert cost is not None
        cost.execution.calibration_shuffle_seed = 99
        with self.assertRaisesRegex(ValueError, "Checkpoint calibration differs"):
            artifact_exists(config)

    def test_completed_checkpoint_reuses_without_download_or_worker(self) -> None:
        config = self.config()
        self.publish(config)
        folder = self.root / "cases/smollm2_135m/smoothquant_w8a8"
        save_json(folder / "request.json", request_identity(config))
        save_json(folder / "restore_passed.json", {"status": "passed"})
        with (
            patch("scripts.quantize_five_models.ensure_model") as download,
            patch("scripts.quantize_five_models.invoke") as worker,
        ):
            self.assertEqual(run_case(config), "reused")
        download.assert_not_called()
        worker.assert_not_called()

    def test_changed_settings_and_incomplete_artifacts_are_rejected(self) -> None:
        config = self.config()
        self.publish(config)
        folder = self.root / "cases/smollm2_135m/smoothquant_w8a8"
        save_json(folder / "request.json", request_identity(config))
        assert config.quantization is not None
        config.quantization.settings.calibration_max_length = 64
        with self.assertRaisesRegex(ValueError, "Settings changed"):
            run_case(config)
        loading = config.model_loading
        assert loading is not None and loading.quantized_path is not None
        (self.root / loading.quantized_path / "model.pt").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete checkpoint"):
            artifact_exists(config)

    def test_saved_checkpoint_without_restore_marker_is_restored_not_requantized(
        self,
    ) -> None:
        config = self.config("omniquant")
        self.publish(config)
        folder = self.root / "cases/smollm2_135m/omniquant_w8a8"
        save_json(folder / "request.json", request_identity(config))
        with (
            patch("scripts.quantize_five_models.ensure_model"),
            patch("scripts.quantize_five_models.ensure_dataset"),
            patch("scripts.quantize_five_models.invoke") as worker,
        ):
            self.assertEqual(run_case(config), "saved")
        worker.assert_called_once_with(
            folder / "config.yaml", ["load"], folder / "pipeline.log"
        )
        self.assertTrue((folder / "restore_passed.json").is_file())

    def test_interrupted_download_is_not_published_and_next_attempt_can_resume(
        self,
    ) -> None:
        config = self.config()
        staging = self.root / ".downloads/smollm2_135m"
        staging.mkdir(parents=True)
        with patch(
            "src.models.model_downloader.ModelDownloader.download",
            side_effect=RuntimeError("interrupted"),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                ensure_model(config)
        self.assertFalse((self.root / "full_models/smollm2_135m").exists())
        (staging / "config.json").write_text('{"model_type": "llama"}')
        (staging / "model.safetensors").write_bytes(b"fixture")
        with patch("src.models.model_downloader.ModelDownloader.download") as download:
            ensure_model(config)
            ensure_model(config)
        download.assert_called_once()
        self.assertTrue(
            (self.root / "full_models/smollm2_135m/download_complete.json").is_file()
        )

    def test_case_failure_is_reported_and_does_not_stop_other_cases(self) -> None:
        arguments = [
            "quantize_five_models",
            "--output-root",
            str(self.root),
            "--models",
            "smollm2_135m",
            "--methods",
            "smoothquant",
            "omniquant",
            "--weight-bits",
            "8",
        ]
        worker = Mock(side_effect=[RuntimeError("example failure"), "saved"])
        with (
            patch.object(sys, "argv", arguments),
            patch(
                "scripts.quantize_five_models.resolve_revision", return_value="a" * 40
            ),
            patch("scripts.quantize_five_models.run_case", worker),
        ):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 1)
        self.assertEqual(worker.call_count, 2)
        records = json.loads((self.root / "summary.json").read_text())
        self.assertEqual([row["status"] for row in records], ["failed", "saved"])


if __name__ == "__main__":
    unittest.main()
