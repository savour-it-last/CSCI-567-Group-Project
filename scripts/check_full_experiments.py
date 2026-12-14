"""Offline evaluation planning, strict checkpoint reuse, and saved-cost checks."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from scripts.quantize_five_models import (
    MODEL_IDS,
    REPOSITORY,
    Settings,
    case_config,
    save_json,
)
from scripts.run_full_experiments import (
    ACCURACY_TASKS,
    VARIANTS,
    Options,
    accuracy_subset,
    collect_jobs,
    comparison,
    comparisons,
    completed,
    digest_file,
    lock_hardware,
    lock_protocol,
    main,
    prepare_job,
    record_experiment_hardware,
    recorded_case,
    save_table,
    saved_cost_hardware,
    task_config,
    worker,
)
from src.models.config import TopLevelConfig
from src.pipeline_runner import PipelineRunner


class FullExperimentChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.inputs = self.root / "saved"
        self.options = Options(self.inputs, self.inputs / "full_experiments")
        self.template_path = REPOSITORY / "configs/acquisition.yaml"
        self.template = PipelineRunner.read_config(self.template_path)
        self.quant_template = PipelineRunner.read_config(
            REPOSITORY / "configs/all_quantizers_cuda_smoke.yaml"
        )
        save_json(
            self.inputs / "model_revisions.json",
            {
                key: {"source": source, "revision": "a" * 40}
                for key, source in MODEL_IDS.items()
            },
        )

    def publish(self, model: str, variant: str) -> None:
        full = self.inputs / "full_models" / model
        full.mkdir(parents=True, exist_ok=True)
        (full / "config.json").write_text("{}")
        (full / "model.safetensors").write_bytes(b"synthetic full weights")
        if variant == "fp16":
            return
        method, width = variant.split("_w")
        bits = int(width[0])
        settings = Settings(self.inputs)
        if model == "qwen25_15b" and method == "omniquant":
            settings = replace(
                settings, omniquant_dtype="float32", omniquant_let_lr=0.0005
            )
        config = case_config(
            self.quant_template, settings, model, "a" * 40, method, bits
        )
        source = self.inputs / "cases" / model / variant
        source.mkdir(parents=True)
        (source / "config.yaml").write_text(
            yaml.safe_dump(config.model_dump(mode="json"))
        )
        destination = self.inputs / "quantized" / model / variant / "checkpoint"
        destination.mkdir(parents=True)
        for name in ("config.json", "tokenizer_config.json"):
            (destination / name).write_text("{}")
        (destination / "model.pt").write_bytes(b"synthetic quantized weights")
        assert config.quantization is not None
        manifest = {
            "model_source": MODEL_IDS[model],
            "model_revision": "a" * 40,
            "settings": config.quantization.settings.model_dump(mode="json"),
            "recipe": config.quantization.model_dump(mode="json"),
            "calibration": {"dataset": "wikitext2", "samples": 128},
        }
        (destination / "artifact.yaml").write_text(yaml.safe_dump(manifest))
        cost = config.experiments.quantization_cost
        assert cost is not None
        logical = {
            "model": model,
            "variant": variant,
            "dataset": "wikitext2",
            "split": "train",
            "protocol_id": cost.execution.protocol_id,
            "call_id": "repetition:0",
            "repetition": 0,
            "elapsed_seconds": 3.5,
            "peak_gpu_memory_bytes": 2048,
        }
        aliases = cost.execution.output_columns.model_dump()
        save_table(
            source / "quantization_cost.csv",
            [{aliases[name]: value for name, value in logical.items()}],
        )

    def config(
        self, variant: str = "smoothquant_w8a8", model: str = "smollm2_135m"
    ) -> tuple[TopLevelConfig, dict[str, object]]:
        self.publish(model, variant)
        return recorded_case(self.template, self.options, model, variant)

    def test_full_plan_has_35_cases_275_jobs_and_never_selects_quantization(
        self,
    ) -> None:
        for model in MODEL_IDS:
            for variant in VARIANTS:
                self.publish(model, variant)
        buffer = io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["run_full_experiments", "--models-root", str(self.inputs), "--plan"],
            ),
            contextlib.redirect_stdout(buffer),
        ):
            main()
        report = json.loads(buffer.getvalue())
        self.assertEqual(len(report["cases"]), 35)
        self.assertEqual(len(report["jobs"]), 275)
        forbidden = {
            "model",
            "quantize",
            "prepare_quantizer",
            "experiment_quantization_cost",
        }
        self.assertTrue(
            all(not forbidden.intersection(job["modules"]) for job in report["jobs"])
        )
        self.assertFalse(self.options.output.exists())

    def publish_accuracy_subsets(self) -> Options:
        from datasets import Dataset, DatasetDict

        from src.pipelines.dataset_subset import DatasetSubsetPipelineRunner

        config = self.template.model_copy(deep=True)
        config.top_level_path = self.inputs
        settings = config.dataset_subsets
        assert settings is not None
        for name, selection in settings.datasets.items():
            selection.size = 3
            rows = []
            for index in range(8):
                row = {
                    "id": f"question-{index}",
                    "question": f"Question {index}",
                    "answerKey": "A",
                    "answer": 0,
                    "subject": "math",
                    "goal": f"Goal {index}",
                    "sol1": "yes",
                    "sol2": "no",
                    "label": "0",
                    "ind": index % 2,
                    "ctx_a": f"Someone acts {index}.",
                    "ctx_b": "Then they",
                    "activity_label": "Making tea",
                    "endings": ["add water.", "leave."],
                    "choices": {"text": ["yes", "no"], "label": ["A", "B"]}
                    if name.startswith("arc_")
                    else ["yes", "no", "maybe", "unknown"],
                }
                rows.append(row)
            destination = self.inputs / "datasets" / config.datasets[name].folder
            DatasetDict({selection.split: Dataset.from_list(rows)}).save_to_disk(
                str(destination)
            )
        DatasetSubsetPipelineRunner(config).run()
        return replace(
            self.options,
            output=self.inputs / "subset_experiments",
            accuracy_subsets_root=self.inputs / settings.output_path,
        )

    def test_subset_plan_reuses_all_recipes_and_keeps_full_wikitext(self) -> None:
        options = self.publish_accuracy_subsets()
        assert options.accuracy_subsets_root is not None
        for name in ACCURACY_TASKS:
            accuracy_subset(options, self.template, name, verify=True)
        for model in MODEL_IDS:
            for variant in VARIANTS:
                self.publish(model, variant)
                base, _ = recorded_case(self.template, options, model, variant)
                self.assertEqual(
                    base.datasets["wikitext2"], self.template.datasets["wikitext2"]
                )
                if variant != "fp16":
                    saved = PipelineRunner.read_config(
                        self.inputs / "cases" / model / variant / "config.yaml"
                    )
                    self.assertEqual(base.quantization, saved.quantization)
                for name in ACCURACY_TASKS:
                    self.assertEqual(
                        base.datasets[name].folder, options.accuracy_subsets_root / name
                    )
                    self.assertEqual(
                        base.experiments.accuracy.datasets[name].columns.entry_id,
                        "source_entry_id",
                    )
        output = io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                [
                    "run_full_experiments",
                    "--models-root",
                    str(self.inputs),
                    "--accuracy-subsets-root",
                    str(options.accuracy_subsets_root),
                    "--plan",
                ],
            ),
            contextlib.redirect_stdout(output),
        ):
            main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["output_root"], str(options.output.resolve()))
        self.assertEqual(len(report["jobs"]), 275)
        self.assertTrue(all(case["status"] == "available" for case in report["cases"]))
        self.assertFalse(options.output.exists())

    def test_subset_accuracy_pipeline_scores_exact_selected_rows_and_resumes(
        self,
    ) -> None:
        from scripts.check_accuracy_experiment import ObserverFixture, ScoringFixture
        from src.datasets.dataset_downloader import DatasetDownloader
        from src.factories.benchmarks import benchmark_menu
        from src.models.base import ModelBundle
        from src.models.model_downloader import ModelDownloader
        from src.pipeline_runner import AccuracyPipelineRunner, BenchmarkPipelineRunner

        options = self.publish_accuracy_subsets()
        self.publish("smollm2_135m", "fp16")
        base, _ = recorded_case(self.template, options, "smollm2_135m", "fp16")
        model = MagicMock()
        model.training = False
        bundle = ModelBundle(model, MagicMock(), self.root, self.root, "cpu", "float16")
        for name in ACCURACY_TASKS:
            config = task_config(base, options, "fp16", "accuracy", name)
            assert config.model_loading is not None
            config.model_loading.device = "cpu"
            execution = config.experiments.accuracy.execution
            assert execution is not None
            self.assertEqual(execution.protocol_id, "subset_saved_models_v1")
            path = options.output / execution.output_file
            scoring = ScoringFixture(path)
            pipeline = AccuracyPipelineRunner(
                config,
                PipelineRunner(config, ModelDownloader(), DatasetDownloader()),
                scoring,
                ObserverFixture().observer,
            )
            pipeline.run(bundle)
            expected_calls = 12 if name == "mmlu" else 6
            self.assertEqual(len(scoring.calls), expected_calls)
            BenchmarkPipelineRunner(config, benchmark_menu["accuracy"]).run_accuracy()
            with path.with_name("summary.csv").open(newline="") as stream:
                summaries = list(csv.DictReader(stream))
            self.assertTrue(all(row["questions"] == "3" for row in summaries))
            pipeline.run(bundle)
            self.assertEqual(len(scoring.calls), expected_calls)

    def test_subset_identity_rejects_source_changes_and_mixed_resume(self) -> None:
        options = self.publish_accuracy_subsets()
        lock_protocol(options, self.template_path, plan=False)
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            lock_protocol(
                replace(options, accuracy_subsets_root=None),
                self.template_path,
                plan=False,
            )
        assert options.accuracy_subsets_root is not None
        manifest_path = options.accuracy_subsets_root / "arc_easy/selection.json"
        data = json.loads(manifest_path.read_text())
        data["source"]["revision"] = "different"
        save_json(manifest_path, data)
        with self.assertRaisesRegex(ValueError, "Subset source"):
            accuracy_subset(options, self.template, "arc_easy", verify=True)
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            lock_protocol(options, self.template_path, plan=False)

    def test_full_limits_and_inference_shape_are_explicit(self) -> None:
        base, _ = self.config()
        for kind, dataset in (
            ("accuracy", "mmlu"),
            ("perplexity", "wikitext2"),
            ("inference", "wikitext2"),
        ):
            config = task_config(base, self.options, "smoothquant_w8a8", kind, dataset)
            execution = getattr(config.experiments, kind).execution
            self.assertIsNone(execution.record_limit)
            self.assertTrue(execution.skip_completed_calls)
            if kind == "perplexity":
                self.assertEqual(execution.window_tokens, 2048)
                self.assertEqual(execution.scoring.max_input_tokens, 2048)
            if kind == "inference":
                self.assertEqual(
                    (
                        execution.batch_size,
                        execution.sequence_length,
                        execution.warmup_iterations,
                        execution.measured_iterations,
                    ),
                    (1, 128, 10, 100),
                )
        self.assertEqual(
            set(ACCURACY_TASKS),
            {"arc_easy", "arc_challenge", "piqa", "mmlu", "hellaswag"},
        )

    def test_quality_only_plan_preserves_requested_model_order(self) -> None:
        models = ("smollm2_17b", "qwen25_15b", "qwen25_05b", "smollm2_135m")
        for model in models:
            for variant in VARIANTS:
                self.publish(model, variant)
        output = io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                [
                    "run_full_experiments",
                    "--models-root",
                    str(self.inputs),
                    "--models",
                    *models,
                    "--experiments",
                    "accuracy",
                    "perplexity",
                    "--plan",
                ],
            ),
            contextlib.redirect_stdout(output),
        ):
            main()
        report = json.loads(output.getvalue())
        self.assertEqual(len(report["jobs"]), 168)
        self.assertEqual(len(report["cases"]), 28)
        self.assertEqual(
            list(dict.fromkeys(job["model"] for job in report["jobs"])), list(models)
        )
        self.assertEqual(
            {job["experiment"] for job in report["jobs"]}, {"accuracy", "perplexity"}
        )
        self.assertTrue(
            all(
                set(job["modules"]).issubset(
                    {
                        "experiment_accuracy",
                        "accuracy",
                        "experiment_perplexity",
                        "perplexity",
                    }
                )
                for job in report["jobs"]
            )
        )
        selected = replace(self.options, experiments=("accuracy", "perplexity"))
        statuses = comparisons(self.template, selected, {})
        self.assertTrue(all(row["kind"] == "slmq_perf" for row in statuses))

    def test_changing_experiment_selection_requires_separate_results(self) -> None:
        selected = replace(self.options, experiments=("accuracy", "perplexity"))
        lock_protocol(selected, self.template_path, plan=False)
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            lock_protocol(self.options, self.template_path, plan=False)

    def test_saved_fp32_recipe_and_baseline_revision_are_preserved(self) -> None:
        base, metadata = self.config("omniquant_w8a8", "qwen25_15b")
        assert base.model_loading is not None and base.quantization is not None
        assert base.quantization.method == "omniquant"
        self.assertEqual(base.model_loading.dtype, "float32")
        self.assertEqual(metadata["loading_dtype"], "float32")
        self.assertEqual(base.quantization.settings.let_lr, 0.0005)
        baseline, _ = recorded_case(self.template, self.options, "qwen25_15b", "fp16")
        assert baseline.model_loading is not None
        self.assertIsNone(baseline.quantization)
        self.assertEqual(baseline.model_loading.dtype, "float32")
        self.assertEqual(baseline.models["qwen25_15b"].revision, "a" * 40)

    def test_qwen15b_evaluation_uses_fp32_without_changing_saved_recipes(self) -> None:
        for variant in VARIANTS:
            self.publish("qwen25_15b", variant)
            config, metadata = recorded_case(
                self.template, self.options, "qwen25_15b", variant
            )
            assert config.model_loading is not None
            self.assertEqual(config.model_loading.dtype, "float32")
            self.assertEqual(metadata["loading_dtype"], "float32")
            if variant != "fp16":
                saved = PipelineRunner.read_config(
                    self.inputs / "cases/qwen25_15b" / variant / "config.yaml"
                )
                self.assertEqual(config.quantization, saved.quantization)
                self.assertEqual(
                    config.datasets["wikitext2"], saved.datasets["wikitext2"]
                )
        self.publish("qwen25_05b", "fp16")
        smaller, metadata = recorded_case(
            self.template, self.options, "qwen25_05b", "fp16"
        )
        assert smaller.model_loading is not None
        self.assertEqual(smaller.model_loading.dtype, "float16")
        self.assertEqual(metadata["loading_dtype"], "float16")

    def test_opt_in_fp16_keeps_quantizer_recipes_and_selects_stable_attention(
        self,
    ) -> None:
        options = replace(self.options, qwen15b_fp16=True)
        for variant in VARIANTS:
            self.publish("qwen25_15b", variant)
            config, metadata = recorded_case(
                self.template, options, "qwen25_15b", variant
            )
            assert config.model_loading is not None
            self.assertEqual(config.model_loading.dtype, "float16")
            self.assertEqual(metadata["loading_dtype"], "float16")
            self.assertEqual(
                metadata["fp16_attention_stability"], "fp16_sdpa_or_fp32_qk_v1"
            )
            expected = "eager" if variant.startswith("omniquant") else "sdpa"
            self.assertEqual(config.model_loading.attention_implementation, expected)
            if variant != "fp16":
                saved = PipelineRunner.read_config(
                    self.inputs / "cases/qwen25_15b" / variant / "config.yaml"
                )
                self.assertEqual(config.quantization, saved.quantization)
                self.assertEqual(
                    config.datasets["wikitext2"], saved.datasets["wikitext2"]
                )
        lock_protocol(options, self.template_path, plan=False)
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            lock_protocol(self.options, self.template_path, plan=False)

    def test_missing_quantized_artifact_is_rejected_without_any_worker(self) -> None:
        self.publish("smollm2_135m", "spinquant_w8a8")
        checkpoint = (
            self.inputs / "quantized/smollm2_135m/spinquant_w8a8/checkpoint/model.pt"
        )
        checkpoint.unlink()
        with patch("scripts.run_full_experiments.execute_job") as execute:
            with self.assertRaisesRegex(FileNotFoundError, "Missing/incomplete"):
                recorded_case(
                    self.template, self.options, "smollm2_135m", "spinquant_w8a8"
                )
        execute.assert_not_called()

    def test_cost_worker_reads_original_csv_without_model_loading_or_quantization(
        self,
    ) -> None:
        base, metadata = self.config()
        config = task_config(
            base, self.options, "smoothquant_w8a8", "quantization_cost", "wikitext2"
        )
        original = (
            self.inputs / "cases/smollm2_135m/smoothquant_w8a8/quantization_cost.csv"
        )
        previous = original.read_bytes()
        folder = prepare_job(config, metadata, "quantization_cost", "wikitext2")
        with (
            patch(
                "src.factories.quantization_pipelines.QuantizationPipelineFactory.create"
            ) as factory,
            patch("src.pipeline_runner.ModelLoadingPipelineRunner.load_full") as load,
        ):
            worker(folder)
        factory.assert_not_called()
        load.assert_not_called()
        self.assertEqual(original.read_bytes(), previous)
        with (folder / "summary.csv").open(newline="") as stream:
            record = next(csv.DictReader(stream))
        self.assertEqual(record["repetitions"], "1")
        self.assertEqual(float(record["quantization_seconds"]), 3.5)

    def test_worker_uses_direct_native_load_and_never_ensure(self) -> None:
        base, metadata = self.config()
        config = task_config(
            base, self.options, "smoothquant_w8a8", "accuracy", "arc_easy"
        )
        folder = prepare_job(config, metadata, "accuracy", "arc_easy")
        with patch(
            "src.factories.quantization_pipelines.QuantizationPipelineFactory.create"
        ) as factory:
            factory.return_value.load.side_effect = RuntimeError(
                "direct restore reached"
            )
            with self.assertRaisesRegex(RuntimeError, "direct restore reached"):
                worker(folder)
        factory.return_value.load.assert_called_once()
        factory.return_value.ensure.assert_not_called()

    def test_protocol_and_job_identity_reject_changed_settings(self) -> None:
        lock_protocol(self.options, self.template_path, plan=False)
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            lock_protocol(
                replace(self.options, ppl_window=512), self.template_path, plan=False
            )
        base, metadata = self.config()
        config = task_config(
            base, self.options, "smoothquant_w8a8", "accuracy", "arc_easy"
        )
        prepare_job(config, metadata, "accuracy", "arc_easy")
        assert config.experiments.accuracy.execution is not None
        config.experiments.accuracy.execution.scoring.max_input_tokens = 64
        with self.assertRaisesRegex(ValueError, "Job settings/checkpoint changed"):
            prepare_job(config, metadata, "accuracy", "arc_easy")

    def test_done_marker_requires_unchanged_summary(self) -> None:
        base, metadata = self.config()
        config = task_config(
            base, self.options, "smoothquant_w8a8", "accuracy", "arc_easy"
        )
        folder = prepare_job(config, metadata, "accuracy", "arc_easy")
        save_table(folder / "summary.csv", [{"example": 1}])
        save_json(
            folder / "state.json",
            {
                "status": "completed",
                "summary_sha256": digest_file(folder / "summary.csv"),
            },
        )
        self.assertTrue(completed(folder))
        self.assertEqual(len(collect_jobs(self.options.output)), 1)
        (folder / "summary.csv").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            completed(folder)

    def test_hardware_lock_prevents_mixing_vgpu_and_a100_measurements(self) -> None:
        context = {
            "hardware.gpu_name": "GRID A100X-10C",
            "hardware.gpu_total_memory_bytes": "10000",
        }
        lock_hardware(self.options.output, context)
        lock_hardware(self.options.output, dict(context))
        with self.assertRaisesRegex(ValueError, "GPU/runtime changed"):
            lock_hardware(
                self.options.output, {**context, "hardware.gpu_name": "A100-SXM4-40GB"}
            )

    def test_driver_change_warns_and_preserves_original_hardware(self) -> None:
        context = {
            "hardware.gpu_name": "A100",
            "hardware.gpu_total_memory_bytes": "40000",
            "hardware.nvidia_driver": "580.159.03",
            "software.torch": "2.9.1+cu130",
        }
        lock_hardware(self.options.output, context)
        path = self.options.output / "evaluation_hardware.json"
        original = path.read_bytes()
        with self.assertLogs(level="WARNING") as messages:
            lock_hardware(
                self.options.output,
                {**context, "hardware.nvidia_driver": "595.112.07"},
            )
        self.assertIn("580.159.03 to 595.112.07", messages.output[0])
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "software.torch"):
            lock_hardware(self.options.output, {**context, "software.torch": "other"})

    def test_experiment_hardware_history_appends_across_driver_changes(self) -> None:
        folder = self.root / "experiment"
        folder.mkdir()
        old = {"hardware.nvidia_driver": "580", "hardware.gpu_name": "A100"}
        new = {**old, "hardware.nvidia_driver": "595"}
        record_experiment_hardware(folder, old)
        path = folder / "hardware_history.jsonl"
        previous = path.read_bytes()
        record_experiment_hardware(folder, new)
        self.assertTrue(path.read_bytes().startswith(previous))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([row["metadata"] for row in rows], [old, new])
        self.assertTrue(all(row["attempt_started"] for row in rows))

    def test_collected_jobs_use_result_environments_not_latest_attempt(self) -> None:
        base, metadata = self.config()
        config = task_config(
            base, self.options, "smoothquant_w8a8", "inference", "wikitext2"
        )
        folder = prepare_job(config, metadata, "inference", "wikitext2")
        context = {
            "hardware.gpu_name": "A100",
            "hardware.gpu_total_memory_bytes": "40000",
            "hardware.nvidia_driver": "580",
        }
        save_table(folder / "experiment_environment.csv", [context, context])
        record_experiment_hardware(folder, {**context, "hardware.nvidia_driver": "595"})
        save_table(folder / "summary.csv", [{"result": 1}])
        save_json(
            folder / "state.json",
            {
                "status": "completed",
                "summary_sha256": digest_file(folder / "summary.csv"),
            },
        )
        jobs = collect_jobs(self.options.output)
        contexts = next(iter(jobs.values()))["evaluation_hardware"]
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["hardware.nvidia_driver"], "580")

    def test_mixed_driver_inference_is_excluded_and_stale_table_removed(self) -> None:
        jobs = {}
        for variant, driver in (("fp16", "580"), ("smoothquant_w8a8", "595")):
            jobs[("smollm2_135m", variant, "inference")] = {
                "case": {"loading_dtype": "float16"},
                "evaluation_hardware": [{"hardware.nvidia_driver": driver}],
            }
        stale = self.options.output / "tables/slmq_infer.csv"
        save_table(stale, [{"outdated": True}])
        with patch("scripts.run_full_experiments.comparison") as calculate:
            statuses = comparisons(self.template, self.options, jobs)
        calculate.assert_not_called()
        selected = next(
            row
            for row in statuses
            if row["model"] == "smollm2_135m"
            and row["variant"] == "smoothquant_w8a8"
            and row["kind"] == "slmq_infer"
        )
        self.assertEqual(selected["status"], "excluded")
        self.assertEqual(
            selected["reason"], "missing_mixed_or_different_evaluation_hardware"
        )
        self.assertFalse(stale.exists())

    def test_same_driver_inference_comparison_still_runs(self) -> None:
        jobs = {
            ("smollm2_135m", variant, "inference"): {
                "case": {"loading_dtype": "float16"},
                "evaluation_hardware": [{"hardware.nvidia_driver": "595"}],
            }
            for variant in ("fp16", "smoothquant_w8a8")
        }
        result = self.root / "comparison.csv"
        save_table(result, [{"score": 100}])
        with patch(
            "scripts.run_full_experiments.comparison", return_value=result
        ) as calculate:
            comparisons(self.template, self.options, jobs)
        calculate.assert_called_once()
        self.assertTrue((self.options.output / "tables/slmq_infer.csv").is_file())

    def test_missing_or_mixed_saved_cost_hardware_is_not_normalized(self) -> None:
        source = self.root / "cost_environment.csv"
        self.assertEqual(saved_cost_hardware(source), [])
        save_table(
            source,
            [
                {"hardware.gpu_name": "small", "hardware.gpu_total_memory_bytes": "10"},
                {"hardware.gpu_name": "large", "hardware.gpu_total_memory_bytes": "40"},
            ],
        )
        self.assertEqual(len(saved_cost_hardware(source)), 2)
        jobs = {}
        for method in ("smoothquant", "omniquant", "spinquant"):
            variant = f"{method}_w8a8"
            jobs[("smollm2_135m", variant, "quantization_cost")] = {
                "case": {
                    "loading_dtype": "float16",
                    "calibration": {},
                    "cost_repetitions": 1,
                    "cost_protocol": "five_models_quantize_v1",
                    "cost_hardware": [],
                }
            }
        statuses = comparisons(self.template, self.options, jobs)
        row = next(
            entry
            for entry in statuses
            if entry["model"] == "smollm2_135m" and entry["variant"] == "w8a8"
        )
        self.assertEqual(row["status"], "excluded")
        self.assertEqual(row["reason"], "missing_or_mixed_cost_hardware_metadata")

    def test_mixed_fp32_and_fp16_composites_are_explicitly_excluded(self) -> None:
        jobs = {}
        for variant, dtype in (("fp16", "float16"), ("omniquant_w8a8", "float32")):
            for task in [f"accuracy_{name}" for name in ACCURACY_TASKS] + [
                "perplexity",
                "inference",
            ]:
                jobs[("qwen25_15b", variant, task)] = {"case": {"loading_dtype": dtype}}
        statuses = comparisons(self.template, self.options, jobs)
        selected = [
            entry
            for entry in statuses
            if entry["model"] == "qwen25_15b" and entry["variant"] == "omniquant_w8a8"
        ]
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(entry["status"] == "excluded" for entry in selected))

    def test_real_quality_comparison_uses_all_tasks_and_ppl(self) -> None:
        records = []
        for variant, accuracy, ppl in (
            ("fp16", 0.5, 20.0),
            ("smoothquant_w8a8", 0.4, 25.0),
        ):
            for task in ACCURACY_TASKS:
                summary = self.root / f"{variant}_{task}.csv"
                save_table(
                    summary,
                    [
                        {
                            "model": "smollm2_135m",
                            "variant": variant,
                            "dataset": task,
                            "split": self.template.experiments.accuracy.datasets[
                                task
                            ].split,
                            "protocol_id": "full_saved_models_v1",
                            "scoring_rule": "sum",
                            "aggregation": "micro",
                            "questions": 10,
                            "accuracy": accuracy,
                        }
                    ],
                )
                records.append(
                    {
                        "case": {"model": "smollm2_135m"},
                        "kind": "accuracy",
                        "summary": str(summary),
                    }
                )
            summary = self.root / f"{variant}_ppl.csv"
            save_table(
                summary,
                [
                    {
                        "model": "smollm2_135m",
                        "variant": variant,
                        "dataset": "wikitext2",
                        "split": "test",
                        "protocol_id": "full_saved_models_v1",
                        "windows": 10,
                        "scored_tokens": 100,
                        "log_base": "e",
                        "aggregation": "token_weighted",
                        "perplexity": ppl,
                    }
                ],
            )
            records.append(
                {
                    "case": {"model": "smollm2_135m"},
                    "kind": "perplexity",
                    "summary": str(summary),
                }
            )
        path = comparison(
            self.template,
            self.options.output,
            "test",
            "slmq_perf",
            records,
            self.options,
        )
        with path.open(newline="") as stream:
            record = next(csv.DictReader(stream))
        self.assertEqual(record["dataset_count"], "6")
        self.assertEqual(record["includes_perplexity"], "True")
        self.assertAlmostEqual(float(record["score"]), 0.8)

    def test_real_inference_and_fixed_width_cost_comparisons(self) -> None:
        stage = self.template.benchmarks
        assert (
            stage is not None
            and stage.slmq_infer is not None
            and stage.slmq_quant is not None
        )
        records = []
        for variant in ("fp16", "smoothquant_w8a8"):
            source = self.root / f"{variant}_inference.csv"
            values = {
                "model": "smollm2_135m",
                "variant": variant,
                "dataset": "wikitext2",
                "split": "test",
                "protocol_id": "full_saved_models_v1",
                "batch_size": 1,
                "sequence_length": 128,
                "warmup_iterations": 10,
                "measured_iterations": 100,
                "processed_tokens": 12800,
                "throughput_aggregation": "mean_iteration",
                "complete_run": True,
                "memory_bytes": 1000,
                "model_size": 10000,
                "tokens_per_second": 500,
                "macs_per_call": 10000,
            }
            aliases = stage.slmq_infer.columns.model_dump()
            save_table(source, [{aliases[key]: value for key, value in values.items()}])
            records.append(
                {
                    "case": {"model": "smollm2_135m"},
                    "kind": "inference",
                    "summary": str(source),
                }
            )
        result = comparison(
            self.template,
            self.options.output,
            "infer",
            "slmq_infer",
            records,
            self.options,
        )
        with result.open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(float(row["score"]), 1.0)
        records = []
        for index, method in enumerate(
            ("smoothquant", "omniquant", "spinquant"), start=1
        ):
            variant = f"{method}_w8a8"
            source = self.root / f"{variant}_cost.csv"
            values = {
                "model": "smollm2_135m",
                "variant": variant,
                "dataset": "wikitext2",
                "split": "train",
                "protocol_id": "five_models_quantize_v1",
                "repetitions": 1,
                "complete_run": True,
                "time_aggregation": "mean",
                "quantization_seconds": index,
                "memory_bytes": index * 1000,
            }
            aliases = stage.slmq_quant.columns.model_dump()
            save_table(source, [{aliases[key]: value for key, value in values.items()}])
            records.append(
                {
                    "case": {"model": "smollm2_135m", "variant": variant},
                    "kind": "quantization_cost",
                    "summary": str(source),
                }
            )
        result = comparison(
            self.template,
            self.options.output,
            "cost",
            "slmq_quant",
            records,
            self.options,
        )
        with result.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["complete_cohort"] == "True" for row in rows))


if __name__ == "__main__":
    unittest.main()
