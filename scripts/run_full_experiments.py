"""Run full evaluation on the five saved models, without downloading model weights.

Default: five accuracy tasks, full WikiText2 test perplexity, 10 inference
warmups/100 measurements, and summaries of existing quantization-cost records.
No quantization or model-acquisition stage is ever selected.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from scripts.quantize_five_models import MODEL_IDS, REPOSITORY, save_json
from src.models.config import ModelConfig, PipelineModule, TopLevelConfig
from src.pipeline_runner import PipelineRunner
from src.pipelines.dataset_subset import DatasetSubsetPipelineRunner, SubsetManifest

ACCURACY_TASKS = ("arc_easy", "arc_challenge", "piqa", "mmlu", "hellaswag")
VARIANTS = ("fp16",) + tuple(
    f"{method}_w{bits}a8"
    for method in ("smoothquant", "omniquant", "spinquant")
    for bits in (8, 4)
)
STAGES: dict[str, list[PipelineModule]] = {
    "accuracy": ["experiment_accuracy", "accuracy"],
    "perplexity": ["experiment_perplexity", "perplexity"],
    "inference": ["experiment_inference", "inference"],
    "quantization_cost": ["quantization_cost"],
}
QWEN15B_FP16_POLICY = "fp16_sdpa_or_fp32_qk_v1"


@dataclass(frozen=True)
class Options:
    models_root: Path
    output: Path
    tasks: tuple[str, ...] = ACCURACY_TASKS
    device: str = "cuda:0"
    context_tokens: int = 2048
    ppl_window: int = 2048
    sequence_length: int = 128
    warmups: int = 10
    measurements: int = 100
    accuracy_subsets_root: Path | None = None
    experiments: tuple[str, ...] = tuple(STAGES)
    qwen15b_fp16: bool = False


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def accuracy_subset(
    options: Options, template: TopLevelConfig, name: str, *, verify: bool = False
) -> SubsetManifest:
    """Read a published accuracy subset; never acquire or replace its inputs."""
    if options.accuracy_subsets_root is None:
        raise ValueError("An accuracy subset root is required")
    destination = options.accuracy_subsets_root / name
    manifest = SubsetManifest.model_validate_json(
        (destination / "selection.json").read_text(encoding="utf-8")
    )
    if (
        manifest.source != template.datasets[name]
        or manifest.source_input != template.experiments.accuracy.datasets[name]
        or manifest.selection.split != manifest.source_input.split
    ):
        raise ValueError(f"Subset source or accuracy settings differ: {destination}")
    if verify:
        from datasets import DatasetDict, load_from_disk

        source_path = options.models_root / "datasets" / manifest.source.folder
        loaded = load_from_disk(str(source_path))
        if not isinstance(loaded, DatasetDict):
            raise TypeError(f"Expected named source dataset splits: {source_path}")
        source = loaded[manifest.selection.split]
        if (
            source._fingerprint != manifest.source_fingerprint
            or len(source) != manifest.source_rows
        ):
            raise ValueError(
                f"Subset source fingerprint or size changed: {destination}"
            )
        DatasetSubsetPipelineRunner.verify(destination, source, manifest)
    return manifest


def lock_protocol(options: Options, template_path: Path, *, plan: bool) -> None:
    policy = {
        "version": "full_saved_models_v1",
        "models_root": str(options.models_root),
        "accuracy_datasets": list(options.tasks),
        "device": options.device,
        "accuracy_context": options.context_tokens,
        "ppl_window": options.ppl_window,
        "inference_batch_size": 1,
        "inference_sequence_length": options.sequence_length,
        "warmups": options.warmups,
        "measurements": options.measurements,
        "template_sha256": digest_file(template_path),
    }
    if options.experiments != tuple(STAGES):
        policy["experiments"] = list(options.experiments)
    if options.qwen15b_fp16:
        policy["qwen15b_precision"] = QWEN15B_FP16_POLICY
    if options.accuracy_subsets_root is not None:
        policy["version"] = "subset_saved_models_v1"
        policy["accuracy_subsets"] = {
            "root": str(options.accuracy_subsets_root),
            "manifest_sha256": {
                name: digest_file(
                    options.accuracy_subsets_root / name / "selection.json"
                )
                for name in options.tasks
            },
        }
    path = options.output / "protocol.json"
    if path.exists() and read_json(path) != policy:
        raise ValueError(
            f"Evaluation protocol changed; select a new --output-root: {path}"
        )
    if not plan and not path.exists():
        save_json(path, policy)


HARDWARE_FIELDS = (
    "hardware.gpu_name",
    "hardware.gpu_total_memory_bytes",
    "hardware.gpu_compute_capability",
    "hardware.nvidia_driver",
    "software.torch",
)


def saved_cost_hardware(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    contexts = {}
    for row in table_rows(path):
        context = {name: row.get(name, "") for name in HARDWARE_FIELDS}
        if context["hardware.gpu_name"] and context["hardware.gpu_total_memory_bytes"]:
            contexts[json.dumps(context, sort_keys=True)] = context
    return [contexts[key] for key in sorted(contexts)]


def lock_hardware(output: Path, values: dict[str, Any]) -> None:
    context = {name: values.get(name) for name in HARDWARE_FIELDS}
    path = output / "evaluation_hardware.json"
    if path.exists():
        previous = read_json(path)
        changed = [
            name for name in HARDWARE_FIELDS if previous.get(name) != context[name]
        ]
        if any(name != "hardware.nvidia_driver" for name in changed):
            raise ValueError(
                "GPU/runtime changed; choose a new evaluation output root "
                "instead of mixing measurements; "
                f"changed fields: {', '.join(changed)}"
            )
        if changed:
            logging.warning(
                "NVIDIA driver changed from %s to %s; continuing with per-experiment "
                "hardware metadata. Original evaluation_hardware.json is preserved.",
                previous.get("hardware.nvidia_driver"),
                context["hardware.nvidia_driver"],
            )
    if not path.exists():
        save_json(path, context)


def record_experiment_hardware(folder: Path, values: dict[str, Any]) -> None:
    """Append attempt metadata without relabelling earlier experiment results."""
    record = {"attempt_started": utc_now(), "metadata": values}
    with (folder / "hardware_history.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def recorded_case(
    template: TopLevelConfig, options: Options, model: str, variant: str
) -> tuple[TopLevelConfig, dict[str, Any]]:
    """Use the saved recipe/dtype, never recreate it from today's defaults."""
    registry = read_json(options.models_root / "model_revisions.json")
    locked = registry[model]
    if locked["source"] != MODEL_IDS[model]:
        raise ValueError(f"Unexpected model source in revision lock: {model}")
    full = options.models_root / "full_models" / model
    source_config = options.models_root / "cases" / model / variant / "config.yaml"
    manifest: dict[str, Any] = {}
    if variant == "fp16":
        config = template.model_copy(deep=True)
        config.quantization = None
        config.models = {
            model: ModelConfig(
                source=locked["source"],
                revision=locked["revision"],
                folder=Path(model),
                allow_patterns=["*.json", "model*.safetensors"],
            )
        }
        weights = sorted(full.glob("model*.safetensors"))
        if not (full / "config.json").is_file() or not weights:
            raise FileNotFoundError(f"Missing full model weights: {full}")
        checkpoint = full
    else:
        config = PipelineRunner.read_config(source_config)
        if config.run.model != model or config.quantization is None:
            raise ValueError(f"Saved config does not describe {model}/{variant}")
        loading = config.model_loading
        if loading is None or loading.quantized_path is None:
            raise ValueError(
                f"Saved config has no quantized checkpoint: {source_config}"
            )
        # Batch quantization writes these paths under the selected model root.
        checkpoint = options.models_root / "quantized" / model / variant / "checkpoint"
        for name in (
            "artifact.yaml",
            "model.pt",
            "config.json",
            "tokenizer_config.json",
        ):
            path = checkpoint / name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing/incomplete saved checkpoint: {path}")
        manifest = yaml.safe_load((checkpoint / "artifact.yaml").read_text())
        if (manifest["model_source"], manifest["model_revision"]) != (
            locked["source"],
            locked["revision"],
        ):
            raise ValueError(
                f"Checkpoint disagrees with locked model revision: {checkpoint}"
            )
        saved_model = config.models[model]
        if (saved_model.source, saved_model.revision) != (
            locked["source"],
            locked["revision"],
        ):
            raise ValueError(f"Saved config disagrees with model lock: {source_config}")
        saved_recipe = config.quantization.model_dump(mode="json")
        actual_recipe = manifest.get("recipe")
        if config.quantization.method == "smoothquant":
            saved_recipe, actual_recipe = saved_recipe["settings"], manifest["settings"]
        if actual_recipe != saved_recipe:
            raise ValueError(
                f"Checkpoint recipe differs from saved config: {source_config}"
            )
        weights = [checkpoint / "model.pt"]
        loading.quantized_path = checkpoint
    config.top_level_path = options.output
    config.run.model, config.run.matrix = model, None
    config.paths.full_models = options.models_root / "full_models"
    config.paths.datasets = options.models_root / "datasets"
    config.run.datasets = list(options.tasks) + ["wikitext2"]
    loading = config.model_loading
    if loading is None:
        raise ValueError("Template requires model_loading")
    loading.device = options.device
    loading.local_files_only = True
    loading.checkpoint_path = full
    loading.tokenizer_path = full
    if variant == "fp16":
        loading.dtype, loading.quantized_path = "float16", None
    if model == "qwen25_15b" and options.qwen15b_fp16:
        loading.dtype = "float16"
        loading.attention_implementation = (
            "eager"
            if config.quantization is not None
            and config.quantization.method == "omniquant"
            else "sdpa"
        )
    elif model == "qwen25_15b" and loading.dtype == "float16":
        # Qwen2 eager attention can overflow Q @ K before the scorer's FP32
        # log-softmax. Restore/load directly into FP32, including native/fake
        # quantized models; changing the score dtype after forward is too late.
        logging.warning(
            "Evaluating %s/%s in float32 to avoid eager float16 attention NaNs; "
            "the fp16 baseline key is retained and loading_dtype records float32",
            model,
            variant,
        )
        loading.dtype = "float32"
    # Keep the recorded WikiText2 source for native checkpoint calibration checks.
    if config.datasets.get("wikitext2") != template.datasets["wikitext2"]:
        raise ValueError(
            "Saved calibration WikiText2 source differs from evaluation template"
        )
    config.datasets = template.model_copy(deep=True).datasets
    config.experiments.accuracy = template.experiments.accuracy.model_copy(deep=True)
    config.experiments.perplexity = template.experiments.perplexity.model_copy(
        deep=True
    )
    config.experiments.inference = template.experiments.inference.model_copy(deep=True)
    if options.accuracy_subsets_root is not None:
        for name in options.tasks:
            subset = accuracy_subset(options, template, name)
            config.datasets[name].folder = options.accuracy_subsets_root / name
            config.experiments.accuracy.datasets[
                name
            ].columns.entry_id = subset.trace_columns.entry_id
    config.benchmarks = (
        template.benchmarks.model_copy(deep=True) if template.benchmarks else None
    )
    cost = config.experiments.quantization_cost
    metadata = {
        "model": model,
        "model_id": MODEL_IDS[model],
        "variant": variant,
        "loading_dtype": loading.dtype,
        "checkpoint": str(checkpoint),
        "source_config": str(source_config) if variant != "fp16" else None,
        "manifest_sha256": digest_file(checkpoint / "artifact.yaml")
        if manifest
        else None,
        "source_identity": manifest.get("source_identity"),
        "calibration": manifest.get("calibration"),
        "weights": [
            {
                "name": p.name,
                "bytes": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in weights
        ],
        "cost_csv": str(source_config.parent / "quantization_cost.csv")
        if manifest
        else None,
        "cost_repetitions": cost.execution.repetitions if cost and manifest else None,
        "cost_protocol": cost.execution.protocol_id if cost and manifest else None,
        "cost_hardware": saved_cost_hardware(
            source_config.parent / "quantization_cost_environment.csv"
        )
        if manifest
        else [],
    }
    if model == "qwen25_15b" and options.qwen15b_fp16:
        metadata["fp16_attention_stability"] = QWEN15B_FP16_POLICY
    return config, metadata


def task_config(
    base: TopLevelConfig, options: Options, variant: str, kind: str, dataset: str
) -> TopLevelConfig:
    config = base.model_copy(deep=True)
    stage = config.benchmarks
    if stage is None:
        raise ValueError("Evaluation template requires benchmarks")
    config.run.modules = STAGES[kind]
    task = f"accuracy_{dataset}" if kind == "accuracy" else kind
    folder = Path("cases") / config.run.model / variant / task
    stage.input_path = stage.output_path = Path(".")
    stage.skip_existing_outputs = True
    if kind == "quantization_cost":
        source = config.experiments.quantization_cost
        if source is None or stage.quantization_cost is None:
            raise ValueError("No saved quantization-cost settings")
        benchmark = stage.quantization_cost
        benchmark.columns = source.execution.output_columns.model_copy(deep=True)
        benchmark.input_files = [
            options.models_root
            / "cases"
            / config.run.model
            / variant
            / "quantization_cost.csv"
        ]
        benchmark.output_file = folder / "summary.csv"
        benchmark.params.expected_repetitions = source.execution.repetitions
        benchmark.params.require_gpu_memory = benchmark.params.require_complete_run = (
            True
        )
        return config
    source = getattr(config.experiments, kind)
    execution = source.execution
    if execution is None:
        raise ValueError(f"Missing {kind} execution settings")
    execution.variant = variant
    execution.protocol_id = (
        "subset_saved_models_v1"
        if options.accuracy_subsets_root is not None
        else "full_saved_models_v1"
    )
    execution.output_file = folder / "experiment.csv"
    execution.record_limit = None
    execution.skip_completed_calls = True
    execution.observer.sampling_interval_seconds = 1.0
    execution.observer.synchronize_device = (
        execution.observer.reset_cuda_peak_memory
    ) = True
    if kind == "accuracy":
        execution.dataset = dataset
        execution.scoring.max_input_tokens = options.context_tokens
        assert stage.accuracy is not None
        stage.accuracy.params.baseline_variant = None
        stage.accuracy.params.zero_baseline = "record_null"
    elif kind == "perplexity":
        execution.window_tokens = execution.scoring.max_input_tokens = (
            options.ppl_window
        )
        execution.remainder = "drop"
        execution.scoring.overflow = "error"
    else:
        execution.batch_size, execution.sequence_length = 1, options.sequence_length
        execution.warmup_iterations, execution.measured_iterations = (
            options.warmups,
            options.measurements,
        )
        execution.storage_patterns = ["model*.safetensors", "model.pt"]
        assert stage.inference is not None
        parameters = stage.inference.params
        parameters.batch_size, parameters.sequence_length = 1, options.sequence_length
        parameters.warmup_iterations, parameters.measured_iterations = (
            options.warmups,
            options.measurements,
        )
        parameters.require_gpu_memory = parameters.require_complete_run = True
    benchmark = getattr(stage, kind)
    benchmark.columns = execution.output_columns.model_copy(deep=True)
    benchmark.input_files, benchmark.output_file = (
        [execution.output_file],
        folder / "summary.csv",
    )
    return TopLevelConfig.model_validate(config.model_dump())


def ensure_dataset(root: Path, name: str, config: TopLevelConfig) -> None:
    from src.datasets.dataset_downloader import DatasetDownloader

    selected = config.datasets[name]
    destination = root / "datasets" / selected.folder
    identity = selected.model_dump(mode="json")
    marker = destination / "download_complete.json"
    if destination.exists():
        if not marker.is_file() or read_json(marker) != identity:
            raise ValueError(
                f"Dataset is incomplete or has unverified provenance: {destination}"
            )
        return
    print(f"Acquiring full dataset {name}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        DatasetDownloader().download(selected, None).save_to_disk(str(staging))
        save_json(staging / marker.name, identity)
        os.replace(staging, destination)


def prepare_job(
    config: TopLevelConfig, metadata: dict[str, Any], kind: str, dataset: str
) -> Path:
    variant = str(metadata["variant"])
    task = f"accuracy_{dataset}" if kind == "accuracy" else kind
    folder = config.top_level_path / "cases" / config.run.model / variant / task
    identity = {
        "config": config.model_dump(mode="json"),
        "case": metadata,
        "kind": kind,
        "dataset": dataset,
        "task": task,
    }
    if kind == "quantization_cost":
        identity["cost_csv_sha256"] = digest_file(Path(metadata["cost_csv"]))
    request = folder / "request.json"
    if request.exists() and read_json(request) != identity:
        raise ValueError(
            f"Job settings/checkpoint changed; choose a new output root: {folder}"
        )
    folder.mkdir(parents=True, exist_ok=True)
    save_json(request, identity)
    (folder / "config.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return folder


def completed(folder: Path) -> bool:
    state = folder / "state.json"
    summary = folder / "summary.csv"
    if not state.exists() or read_json(state).get("status") != "completed":
        return False
    record = read_json(state)
    if not summary.is_file() or digest_file(summary) != record["summary_sha256"]:
        raise ValueError(f"Completed summary is missing or changed: {summary}")
    return True


def worker(folder: Path) -> None:
    """Restore directly: never call ensure(), which can trigger quantization."""
    from src.factories.benchmarks import benchmark_menu
    from src.factories.quantization_pipelines import QuantizationPipelineFactory
    from src.model_runners.forward import ForwardModelRunner
    from src.model_runners.likelihood import LikelihoodModelRunner
    from src.models.model_loader import HuggingFaceModelLoader
    from src.observers.environment import EnvironmentObserver
    from src.pipeline_runner import (
        AccuracyPipelineRunner,
        BenchmarkPipelineRunner,
        InferencePipelineRunner,
        ModelLoadingPipelineRunner,
        PerplexityPipelineRunner,
    )

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = PipelineRunner.read_config(folder / "config.yaml")
    request = read_json(folder / "request.json")
    kind = request["kind"]
    if config.run.modules != STAGES[kind]:
        raise ValueError("Worker accepts evaluation/saved-cost stages only")
    if kind != "quantization_cost":
        loading = config.model_loading
        if loading is None:
            raise ValueError("Missing saved model loading settings")
        if loading.quantized_path is None:
            bundle = ModelLoadingPipelineRunner(
                config, HuggingFaceModelLoader()
            ).load_full()
        else:
            checkpoint = config.top_level_path / loading.quantized_path
            if not (checkpoint / "model.pt").is_file():
                raise FileNotFoundError(
                    f"Saved checkpoint required; will not quantize: {checkpoint}"
                )
            bundle = QuantizationPipelineFactory.create(config).load(checkpoint)
        precision_policy = request["case"].get("fp16_attention_stability")
        if precision_policy is not None:
            if precision_policy != QWEN15B_FP16_POLICY:
                raise ValueError(
                    f"Unsupported attention stability policy: {precision_policy}"
                )
            from src.model_runners.stable_attention import configure_fp16_attention

            configure_fp16_attention(bundle)
        from src.datasets.dataset_downloader import DatasetDownloader
        from src.models.model_downloader import ModelDownloader

        datasets = PipelineRunner(config, ModelDownloader(), DatasetDownloader())
        execution = getattr(config.experiments, kind).execution
        observer = EnvironmentObserver(loading.device, execution.observer)
        hardware = observer.metadata_values()
        record_experiment_hardware(folder, hardware)
        lock_hardware(config.top_level_path, hardware)
        if kind == "accuracy":
            AccuracyPipelineRunner(
                config, datasets, LikelihoodModelRunner(), observer
            ).run(bundle)
        elif kind == "perplexity":
            PerplexityPipelineRunner(
                config, datasets, LikelihoodModelRunner(), observer
            ).run(bundle)
        elif kind == "inference":
            InferencePipelineRunner(
                config, datasets, ForwardModelRunner(), observer
            ).run(bundle)
        else:
            raise ValueError(f"Unsupported experiment: {kind}")
    benchmark = BenchmarkPipelineRunner(config, benchmark_menu[kind])
    getattr(benchmark, f"run_{kind}")()
    if not (folder / "summary.csv").is_file():
        raise FileNotFoundError("Benchmark did not produce its summary")


def execute_job(folder: Path, *, live_logs: bool) -> None:
    if completed(folder):
        print(f"Reusing completed experiment: {folder}", flush=True)
        return
    save_json(folder / "state.json", {"status": "running", "started": utc_now()})
    print(f"Running {folder}; log: {folder / 'pipeline.log'}", flush=True)
    environment = dict(os.environ, PYTHONUNBUFFERED="1")
    with (folder / "pipeline.log").open("a", encoding="utf-8") as log:
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scripts.run_full_experiments",
                "--worker",
                str(folder),
            ],
            cwd=REPOSITORY,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                if live_logs:
                    print(line, end="", flush=True)
            return_code = process.wait()
    if return_code:
        raise RuntimeError(
            f"Worker exited {return_code}; see {folder / 'pipeline.log'}"
        )
    save_json(
        folder / "state.json",
        {
            "status": "completed",
            "finished": utc_now(),
            "summary_sha256": digest_file(folder / "summary.csv"),
        },
    )
    print(f"Completed {folder}", flush=True)


def table_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save_table(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def collect_jobs(output: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    jobs = {}
    for request in sorted(output.glob("cases/*/*/*/request.json")):
        folder = request.parent
        if completed(folder):
            record = read_json(request)
            record["summary"] = str(folder / "summary.csv")
            if record["kind"] != "quantization_cost":
                execution = record["config"]["experiments"][record["kind"]]["execution"]
                selected = execution["observer"]["files"].get("environment_file")
                environment = (
                    output / selected
                    if selected is not None
                    else folder / "experiment_environment.csv"
                )
                record["evaluation_hardware"] = saved_cost_hardware(environment)
            case = record["case"]
            jobs[(case["model"], case["variant"], record["task"])] = record
    return jobs


def summarize_tables(
    output: Path, jobs: dict[tuple[str, str, str], dict[str, Any]]
) -> None:
    for kind in STAGES:
        rows = []
        for record in jobs.values():
            if record["kind"] != kind:
                continue
            for row in table_rows(Path(record["summary"])):
                rows.append(
                    {
                        **row,
                        "loading_dtype": record["case"]["loading_dtype"],
                        "checkpoint": record["case"]["checkpoint"],
                        "measurement_source": "saved_quantization"
                        if kind == "quantization_cost"
                        else "full_evaluation",
                        "hardware_contexts": json.dumps(
                            record["case"].get("cost_hardware", [])
                            if kind == "quantization_cost"
                            else record.get("evaluation_hardware", []),
                            sort_keys=True,
                        ),
                    }
                )
        save_table(output / "tables" / f"{kind}.csv", rows)


def comparison(
    template: TopLevelConfig,
    output: Path,
    name: str,
    kind: str,
    records: list[dict[str, Any]],
    options: Options,
) -> Path:
    from src.factories.benchmarks import benchmark_menu
    from src.pipeline_runner import BenchmarkPipelineRunner

    config = template.model_copy(deep=True)
    stage = config.benchmarks
    assert stage is not None
    case = records[-1]["case"]
    stage.input_path = Path(".")
    stage.output_path = Path(".")
    stage.skip_existing_outputs = False
    settings = getattr(stage, kind)
    settings.output_file = Path("result.csv")
    settings.input_files = [
        Path(record["summary"]) for record in records if record["kind"] != "perplexity"
    ]
    if kind == "slmq_perf":
        settings.params.baseline_variant = "fp16"
        settings.params.datasets = {
            task: template.experiments.accuracy.datasets[task].split
            for task in options.tasks
        }
        settings.params.require_complete_suite = True
        settings.params.zero_baseline = "record_null"
        assert settings.perplexity is not None
        settings.perplexity.input_files = [
            Path(record["summary"])
            for record in records
            if record["kind"] == "perplexity"
        ]
    elif kind == "slmq_infer":
        settings.params.models = [case["model"]]
        settings.params.baseline_variant = "fp16"
        settings.params.require_complete_inputs = (
            settings.params.require_complete_cohort
        ) = True
        settings.params.efficiency_measure = "tokens_per_second"
    else:
        settings.params.models = [case["model"]]
        settings.params.variants = [record["case"]["variant"] for record in records]
        settings.params.require_complete_inputs = (
            settings.params.require_complete_cohort
        ) = True
    destination = output / "comparisons" / name / f"{kind}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".summary-", dir=destination.parent) as temporary:
        config.top_level_path = Path(temporary)
        runner = BenchmarkPipelineRunner(config, benchmark_menu[kind])
        getattr(runner, f"run_{kind}")()
        os.replace(Path(temporary) / "result.csv", destination)
    return destination


def comparisons(
    template: TopLevelConfig,
    options: Options,
    jobs: dict[tuple[str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    statuses: list[dict[str, Any]] = []
    for model in MODEL_IDS:
        for variant in VARIANTS[1:]:
            for kind, tasks in (
                (
                    "slmq_perf",
                    [f"accuracy_{task}" for task in options.tasks] + ["perplexity"],
                ),
                ("slmq_infer", ["inference"]),
            ):
                if kind == "slmq_perf" and not {"accuracy", "perplexity"}.issubset(
                    options.experiments
                ):
                    continue
                if kind == "slmq_infer" and "inference" not in options.experiments:
                    continue
                entry: dict[str, Any] = {
                    "model": model,
                    "variant": variant,
                    "kind": kind,
                }
                keys = [
                    (model, name, task) for name in ("fp16", variant) for task in tasks
                ]
                if not all(key in jobs for key in keys):
                    entry.update(status="pending", reason="missing_complete_inputs")
                else:
                    records = [jobs[key] for key in keys]
                    if (
                        len({record["case"]["loading_dtype"] for record in records})
                        != 1
                    ):
                        entry.update(
                            status="excluded",
                            reason="loading_dtype_differs_from_fp16_baseline",
                        )
                    elif kind == "slmq_infer" and (
                        any(
                            len(record.get("evaluation_hardware", [])) != 1
                            for record in records
                        )
                        or len(
                            {
                                json.dumps(
                                    record["evaluation_hardware"], sort_keys=True
                                )
                                for record in records
                            }
                        )
                        != 1
                    ):
                        entry.update(
                            status="excluded",
                            reason="missing_mixed_or_different_evaluation_hardware",
                        )
                    else:
                        try:
                            path = comparison(
                                template,
                                options.output,
                                f"{model}/{variant}",
                                kind,
                                records,
                                options,
                            )
                            entry.update(status="completed", output=str(path))
                        except Exception as error:
                            entry.update(status="failed", reason=str(error))
                statuses.append(entry)
        if "quantization_cost" not in options.experiments:
            continue
        for bits in (8, 4):
            keys = [
                (model, f"{method}_w{bits}a8", "quantization_cost")
                for method in ("smoothquant", "omniquant", "spinquant")
            ]
            entry = {"model": model, "variant": f"w{bits}a8", "kind": "slmq_quant"}
            if not all(key in jobs for key in keys):
                entry.update(status="pending", reason="missing_complete_cost_cohort")
            else:
                records = [jobs[key] for key in keys]
                signatures = {
                    json.dumps(
                        {
                            field: record["case"][field]
                            for field in (
                                "loading_dtype",
                                "calibration",
                                "cost_repetitions",
                                "cost_protocol",
                                "cost_hardware",
                            )
                        },
                        sort_keys=True,
                    )
                    for record in records
                }
                if any(
                    len(record["case"].get("cost_hardware", [])) != 1
                    for record in records
                ):
                    entry.update(
                        status="excluded",
                        reason="missing_or_mixed_cost_hardware_metadata",
                    )
                elif len(signatures) != 1:
                    entry.update(
                        status="excluded",
                        reason="cost_protocol_dtype_or_calibration_differs",
                    )
                else:
                    try:
                        path = comparison(
                            template,
                            options.output,
                            f"{model}/w{bits}a8",
                            "slmq_quant",
                            records,
                            options,
                        )
                        entry.update(status="completed", output=str(path))
                    except Exception as error:
                        entry.update(status="failed", reason=str(error))
            statuses.append(entry)
    save_json(options.output / "comparisons" / "status.json", statuses)
    for kind in ("slmq_perf", "slmq_infer", "slmq_quant"):
        rows = [
            row
            for entry in statuses
            if entry["kind"] == kind and entry["status"] == "completed"
            for row in table_rows(Path(entry["output"]))
        ]
        table = options.output / "tables" / f"{kind}.csv"
        if rows:
            save_table(table, rows)
        else:
            # Do not leave a formerly valid composite table after exclusion.
            # Its source experiment results and metadata remain untouched.
            table.unlink(missing_ok=True)
    return statuses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=Path("/data"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(STAGES),
        default=list(STAGES),
        help="Experiment types to run, in order; saved quantization_cost only summarizes existing records",
    )
    parser.add_argument(
        "--accuracy-subsets-root",
        type=Path,
        help="Use saved accuracy subsets with selection.json; keep full WikiText2",
    )
    parser.add_argument(
        "--base-config", type=Path, default=REPOSITORY / "configs/acquisition.yaml"
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_IDS), default=list(MODEL_IDS)
    )
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    parser.add_argument(
        "--datasets", nargs="+", choices=ACCURACY_TASKS, default=list(ACCURACY_TASKS)
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--qwen15b-fp16",
        action="store_true",
        help="Opt in to FP16 Qwen1.5B with stable attention; use a separate output root",
    )
    parser.add_argument("--accuracy-context", type=int, default=2048)
    parser.add_argument("--ppl-window", type=int, default=2048)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--measurements", type=int, default=100)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument(
        "--live-logs",
        action="store_true",
        help="Stream worker logs to the main terminal",
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.device.startswith("cuda"):
        parser.error("Full CUDA experiments require a CUDA device")
    if (
        min(args.accuracy_context, args.ppl_window, args.sequence_length) < 2
        or args.warmups < 0
        or args.measurements < 1
    ):
        parser.error("Token lengths must be >=2; warmups >=0; measurements >=1")
    root = args.models_root.resolve()
    output = (
        args.output_root.resolve()
        if args.output_root
        else root
        / ("subset_experiments" if args.accuracy_subsets_root else "full_experiments")
    )
    if not (root / "model_revisions.json").is_file():
        parser.error(
            f"Saved model revision lock not found under {root}; check the /data mount"
        )
    protected = [
        root / name for name in ("cases", "quantized", "full_models", "datasets")
    ]
    if args.accuracy_subsets_root is not None:
        subset_root = args.accuracy_subsets_root.resolve()
        protected.append(subset_root)
        if subset_root.is_relative_to(output):
            parser.error("Subset input must be separate from evaluation output")
    if output == root or any(output.is_relative_to(path) for path in protected):
        parser.error(
            "Evaluation output must be separate from the existing quantization cases and inputs"
        )
    options = Options(
        root,
        output,
        tuple(dict.fromkeys(args.datasets)),
        args.device,
        args.accuracy_context,
        args.ppl_window,
        args.sequence_length,
        args.warmups,
        args.measurements,
        args.accuracy_subsets_root.resolve() if args.accuracy_subsets_root else None,
        tuple(dict.fromkeys(args.experiments)),
        args.qwen15b_fp16,
    )
    template = PipelineRunner.read_config(args.base_config)
    lock_protocol(options, args.base_config, plan=args.plan)
    report: dict[str, Any] = {
        "started": utc_now(),
        "models_root": str(root),
        "output_root": str(output),
        "experiments": list(options.experiments),
        "cases": [],
        "jobs": [],
        "quantization": "never run; saved checkpoints reused",
    }
    dataset_errors: dict[str, str] = {}
    if not args.plan:
        required_datasets = (
            list(options.tasks) if "accuracy" in options.experiments else []
        )
        if any(kind != "quantization_cost" for kind in options.experiments):
            required_datasets.append("wikitext2")
        for name in required_datasets:
            try:
                if options.accuracy_subsets_root is not None and name in options.tasks:
                    accuracy_subset(options, template, name, verify=True)
                else:
                    ensure_dataset(root, name, template)
            except Exception as error:
                dataset_errors[name] = str(error)
                print(f"DATASET FAILED {name}: {error}", file=sys.stderr, flush=True)
    report["dataset_errors"] = dataset_errors
    for model in dict.fromkeys(args.models):
        for variant in dict.fromkeys(args.variants):
            try:
                base, metadata = recorded_case(template, options, model, variant)
                report["cases"].append({**metadata, "status": "available"})
            except Exception as error:
                report["cases"].append(
                    {
                        "model": model,
                        "variant": variant,
                        "status": "unavailable",
                        "error": str(error),
                    }
                )
                print(
                    f"UNAVAILABLE {model}/{variant}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            tasks = [
                (kind, dataset)
                for kind in options.experiments
                if kind != "quantization_cost" or variant != "fp16"
                for dataset in (options.tasks if kind == "accuracy" else ("wikitext2",))
            ]
            for kind, dataset in tasks:
                folder: Path | None = None
                entry = {
                    "model": model,
                    "variant": variant,
                    "experiment": kind,
                    "dataset": dataset,
                }
                try:
                    config = task_config(base, options, variant, kind, dataset)
                    if args.plan:
                        report["jobs"].append(
                            {
                                **entry,
                                "status": "planned",
                                "modules": config.run.modules,
                            }
                        )
                        continue
                    if kind != "quantization_cost" and dataset in dataset_errors:
                        raise ValueError(dataset_errors[dataset])
                    folder = prepare_job(config, metadata, kind, dataset)
                    execute_job(folder, live_logs=args.live_logs)
                    entry.update(status="completed", output=str(folder))
                except Exception as error:
                    entry.update(status="failed", error=str(error))
                    if folder is not None:
                        save_json(
                            folder / "state.json",
                            {
                                "status": "failed",
                                "error": str(error),
                                "finished": utc_now(),
                            },
                        )
                    print(
                        f"FAILED {model}/{variant}/{kind}/{dataset}: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
                report["jobs"].append(entry)
                save_json(output / "summary.json", report)
    if args.plan:
        print(json.dumps(report, indent=2))
        return
    jobs = collect_jobs(output)
    summarize_tables(output, jobs)
    report["comparisons"] = comparisons(template, options, jobs)
    report["finished"] = utc_now()
    failures = sum(case["status"] == "unavailable" for case in report["cases"]) + sum(
        job["status"] == "failed" for job in report["jobs"]
    )
    failures += sum(entry["status"] == "failed" for entry in report["comparisons"])
    report["experiments_complete"] = not failures
    report["comparison_exclusions"] = sum(
        entry["status"] == "excluded" for entry in report["comparisons"]
    )
    save_json(output / "summary.json", report)
    print(
        f"Finished with {failures} failures; report: {output / 'summary.json'}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1) from None
