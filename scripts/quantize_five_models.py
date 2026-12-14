"""Download and save six native quantization variants for each requested model.

Run inside the project's quantization image. --plan performs no downloads,
GPU work, or writes. See docs/FIVE_MODEL_QUANTIZATION.md for Docker commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from src.models.config import ModelConfig, TopLevelConfig
from src.pipeline_runner import PipelineRunner
from src.pipelines.quantization import SmoothQuantCalibration
from src.quantizers.smoothquant import SmoothQuantSource

REPOSITORY = Path(__file__).resolve().parents[1]
MODEL_IDS = {
    "smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
    "qwen25_05b": "Qwen/Qwen2.5-0.5B",
    "smollm2_360m": "HuggingFaceTB/SmolLM2-360M",
    "smollm2_17b": "HuggingFaceTB/SmolLM2-1.7B",
    "qwen25_15b": "Qwen/Qwen2.5-1.5B",
}
METHODS = ("smoothquant", "omniquant", "spinquant")
WEIGHT_BITS = (8, 4)


@dataclass(frozen=True)
class Settings:
    output: Path
    device: str = "cuda:0"
    samples: int = 128
    length: int = 512
    omniquant_epochs: int = 5
    spinquant_steps: int = 100
    inputs: Path | None = None
    omniquant_dtype: str = "float16"
    omniquant_let_lr: float | None = None
    omniquant_lwc_lr: float | None = None


def save_json(path: Path, value: Any) -> None:
    """Publish metadata atomically, retaining the old file on an interrupted write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def case_config(
    template: TopLevelConfig,
    settings: Settings,
    key: str,
    revision: str,
    method: str,
    bits: int,
) -> TopLevelConfig:
    matrix = template.run.matrix
    if matrix is None:
        raise ValueError("The template must define the six quantization cases")
    variant = f"{method}_w{bits}a8"
    recipe = next(case.quantization for case in matrix.cases if case.variant == variant)
    if recipe is None:
        raise ValueError(f"Missing recipe: {variant}")
    config = template.model_copy(deep=True)
    config.top_level_path = settings.output
    config.run.model, config.run.matrix = key, None
    config.run.datasets = ["wikitext2"]
    config.run.modules = ["prepare_quantizer", "quantize"]
    config.paths.full_models = Path("full_models")
    config.paths.datasets = Path("datasets")
    if settings.inputs is not None:
        config.paths.full_models = settings.inputs / "full_models"
        config.paths.datasets = settings.inputs / "datasets"
    config.models = {
        key: ModelConfig(
            source=MODEL_IDS[key],
            revision=revision,
            folder=Path(key),
            allow_patterns=[
                "*.json",
                "model*.safetensors",
                "*.txt",
                "tokenizer.model",
                "README.md",
            ],
        )
    }
    config.datasets = {"wikitext2": config.datasets["wikitext2"]}
    config.quantization = recipe.model_copy(deep=True)
    config.quantization.settings.calibration_max_length = settings.length
    if config.quantization.method == "omniquant":
        config.quantization.settings.epochs = settings.omniquant_epochs
        # FP32 optimization avoids FP16 GradScaler warmup skipping a short run.
        config.quantization.settings.deactivate_amp = True
        if settings.omniquant_let_lr is not None:
            config.quantization.settings.let_lr = settings.omniquant_let_lr
        if settings.omniquant_lwc_lr is not None:
            config.quantization.settings.lwc_lr = settings.omniquant_lwc_lr
    elif config.quantization.method == "spinquant":
        config.quantization.settings.optimization_steps = settings.spinquant_steps
    loading = config.model_loading
    cost = config.experiments.quantization_cost
    if loading is None or cost is None:
        raise ValueError("Template requires model loading and calibration settings")
    folder = Path("quantized") / key / variant
    loading.device, loading.dtype = settings.device, "float16"
    if key == "qwen25_15b" and method == "smoothquant":
        # Eager FP16 Q/K products can overflow during calibration and poison
        # activation scales, then the saved smoothed weights.
        loading.attention_implementation = "sdpa"
    if method == "omniquant":
        loading.dtype = (
            "float32" if settings.omniquant_dtype == "float32" else "float16"
        )
    loading.checkpoint_path = settings.output / config.paths.full_models / key
    loading.tokenizer_path = loading.checkpoint_path
    loading.quantized_path = folder / "checkpoint"
    loading.local_files_only = True
    cost.execution.quantizer, cost.execution.variant = method, variant
    cost.execution.protocol_id = "five_models_quantize_v1"
    cost.execution.output_file = Path("cases") / key / variant / "quantization_cost.csv"
    cost.execution.artifacts_path = folder
    cost.execution.artifact_name = Path("checkpoint")
    cost.execution.repetitions = cost.execution.record_limit = 1
    cost.execution.calibration_record_limit = settings.samples
    cost.execution.skip_completed_calls = True
    config.benchmarks = None
    # Revalidate after overrides, including the method-specific recipe.
    return TopLevelConfig.model_validate(config.model_dump())


def request_identity(config: TopLevelConfig) -> dict[str, Any]:
    recipe = config.quantization
    assert recipe is not None
    if recipe.method == "smoothquant":
        source = {
            "revision": SmoothQuantSource.REVISION,
            "patch": SmoothQuantSource.PATCH,
        }
    else:
        patch = REPOSITORY / "environment/patches" / f"{recipe.method}_cuda.patch"
        source = {"patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest()}
    return {"config": config.model_dump(mode="json"), "quantizer_source": source}


def resolve_revision(key: str, output: Path, *, read_only: bool = False) -> str:
    """Resolve main once; subsequent invocations reuse the locked Hub commit."""
    from huggingface_hub import HfApi

    path = output / "model_revisions.json"
    revisions = json.loads(path.read_text()) if path.exists() else {}
    if key not in revisions:
        if read_only:
            raise ValueError(f"No locked revision for {key} in shared inputs: {path}")
        info = HfApi().model_info(MODEL_IDS[key], revision="main")
        if not info.sha:
            raise ValueError(f"No Hub revision returned for {MODEL_IDS[key]}")
        revisions[key] = {"source": MODEL_IDS[key], "revision": info.sha}
        save_json(path, revisions)
    entry = revisions[key]
    if entry["source"] != MODEL_IDS[key]:
        raise ValueError(f"Model ID changed for {key}; choose a new output folder")
    return str(entry["revision"])


def ensure_model(config: TopLevelConfig) -> None:
    from src.models.model_downloader import ModelDownloader

    selected = config.models[config.run.model]
    destination = config.top_level_path / config.paths.full_models / selected.folder
    identity = {"source": selected.source, "revision": selected.revision}
    marker = destination / "download_complete.json"
    if destination.exists():
        if not marker.is_file() or json.loads(marker.read_text()) != identity:
            raise ValueError(f"Unverified or different full model at {destination}")
        return
    # Keep interrupted Hub transfers here so the next call can resume them.
    staging = destination.parent.parent / ".downloads" / config.run.model
    ModelDownloader().download(selected, staging)
    architecture = json.loads((staging / "config.json").read_text())
    if architecture.get("model_type") not in {"llama", "qwen2"}:
        raise ValueError("Only Llama/SmolLM2 and Qwen2 architectures are supported")
    if not list(staging.glob("model*.safetensors")):
        raise FileNotFoundError(f"No safetensors weights downloaded to {staging}")
    save_json(staging / marker.name, identity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, destination)


def ensure_dataset(config: TopLevelConfig) -> None:
    from src.datasets.dataset_downloader import DatasetDownloader

    selected = config.datasets["wikitext2"]
    destination = config.top_level_path / config.paths.datasets / selected.folder
    identity = selected.model_dump(mode="json")
    marker = destination / "download_complete.json"
    if destination.exists():
        if not marker.is_file() or json.loads(marker.read_text()) != identity:
            raise ValueError(f"Unverified or different dataset at {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wikitext-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        DatasetDownloader().download(selected, None).save_to_disk(str(staging))
        save_json(staging / marker.name, identity)
        os.replace(staging, destination)


def artifact_exists(config: TopLevelConfig) -> bool:
    loading = config.model_loading
    recipe = config.quantization
    assert loading is not None and loading.quantized_path is not None
    assert recipe is not None
    path = config.top_level_path / loading.quantized_path
    if not path.exists():
        return False
    for filename in (
        "artifact.yaml",
        "model.pt",
        "config.json",
        "tokenizer_config.json",
    ):
        file = path / filename
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(
                f"Incomplete checkpoint: {file}; it will not be overwritten"
            )
    manifest = yaml.safe_load((path / "artifact.yaml").read_text())
    model = config.models[config.run.model]
    if (manifest["model_source"], manifest["model_revision"]) != (
        model.source,
        model.revision,
    ):
        raise ValueError(f"Checkpoint model identity differs: {path}")
    expected = recipe.model_dump(mode="json")
    actual = manifest.get("recipe")
    if recipe.method == "smoothquant":
        actual, expected = manifest["settings"], expected["settings"]
    if actual != expected:
        raise ValueError(f"Checkpoint recipe differs: {path}")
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
    if manifest.get("calibration") != calibration.model_dump(mode="json"):
        raise ValueError(f"Checkpoint calibration differs: {path}")
    return True


def invoke(config_file: Path, modules: list[str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as stream:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(config_file),
                "--modules",
                *modules,
            ],
            cwd=REPOSITORY,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def run_case(config: TopLevelConfig) -> str:
    cost = config.experiments.quantization_cost
    assert cost is not None
    folder = config.top_level_path / "cases" / config.run.model / cost.execution.variant
    folder.mkdir(parents=True, exist_ok=True)
    request = folder / "request.json"
    identity = request_identity(config)
    loading = config.model_loading
    assert loading is not None and loading.quantized_path is not None
    checkpoint = config.top_level_path / loading.quantized_path
    if request.exists():
        if json.loads(request.read_text()) != identity:
            raise ValueError(
                f"Settings changed for {folder}; choose a fresh output folder"
            )
    elif checkpoint.exists():
        raise ValueError(f"Checkpoint has no matching request record: {checkpoint}")
    else:
        save_json(request, identity)
    config_file = folder / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    verified = folder / "restore_passed.json"
    if artifact_exists(config) and verified.is_file():
        print(f"Reusing {checkpoint}", flush=True)
        return "reused"
    ensure_model(config)
    ensure_dataset(config)
    log = folder / "pipeline.log"
    print(
        f"Running {config.run.model}/{cost.execution.variant}; log: {log}", flush=True
    )
    if not artifact_exists(config):
        invoke(config_file, ["prepare_quantizer", "quantize"], log)
    if not artifact_exists(config):
        raise FileNotFoundError(f"Worker did not publish {checkpoint}")
    # A separate process verifies native restoration and releases all GPU memory.
    invoke(config_file, ["load"], log)
    save_json(verified, {"status": "passed"})
    return "saved"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--inputs-root",
        type=Path,
        help="Reuse model_revisions.json, full_models and datasets from an existing run",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=REPOSITORY / "configs/all_quantizers_cuda_smoke.yaml",
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_IDS), default=list(MODEL_IDS)
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument(
        "--weight-bits",
        nargs="+",
        type=int,
        choices=WEIGHT_BITS,
        default=list(WEIGHT_BITS),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--calibration-length", type=int, default=512)
    parser.add_argument("--omniquant-epochs", type=int, default=5)
    parser.add_argument(
        "--omniquant-dtype", choices=("float16", "float32"), default="float16"
    )
    parser.add_argument("--omniquant-let-lr", type=float)
    parser.add_argument("--omniquant-lwc-lr", type=float)
    parser.add_argument("--spinquant-steps", type=int, default=100)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    values = (
        args.calibration_samples,
        args.calibration_length,
        args.omniquant_epochs,
        args.spinquant_steps,
    )
    if min(values) < 1 or args.calibration_length < 2:
        parser.error(
            "Counts must be positive and calibration length must be at least 2"
        )
    if not args.device.startswith("cuda"):
        parser.error("This script selects the CUDA quantizer implementations")
    for rate in (args.omniquant_let_lr, args.omniquant_lwc_lr):
        if rate is not None and (not 0 < rate < float("inf")):
            parser.error("OmniQuant learning rates must be finite and positive")
    settings = Settings(
        args.output_root.resolve(),
        args.device,
        *values,
        inputs=args.inputs_root.resolve() if args.inputs_root is not None else None,
        omniquant_dtype=args.omniquant_dtype,
        omniquant_let_lr=args.omniquant_let_lr,
        omniquant_lwc_lr=args.omniquant_lwc_lr,
    )
    template = PipelineRunner.read_config(args.base_config)
    results: list[dict[str, Any]] = []
    failures = 0
    for key in dict.fromkeys(args.models):
        try:
            revision = (
                "main"
                if args.plan
                else resolve_revision(
                    key,
                    settings.inputs or settings.output,
                    read_only=settings.inputs is not None,
                )
            )
        except Exception as error:
            results.append({"model": key, "status": "failed", "error": str(error)})
            failures += 1
            save_json(settings.output / "summary.json", results)
            print(f"FAILED {key}: {error}", file=sys.stderr, flush=True)
            continue
        for method in dict.fromkeys(args.methods):
            for bits in dict.fromkeys(args.weight_bits):
                variant = f"{method}_w{bits}a8"
                try:
                    config = case_config(
                        template, settings, key, revision, method, bits
                    )
                    if args.plan:
                        assert config.model_loading is not None
                        print(
                            f"{MODEL_IDS[key]} -> {config.model_loading.quantized_path}"
                        )
                        continue
                    status = run_case(config)
                    results.append({"model": key, "variant": variant, "status": status})
                except Exception as error:
                    if args.plan:
                        raise
                    failures += 1
                    results.append(
                        {
                            "model": key,
                            "variant": variant,
                            "status": "failed",
                            "error": str(error),
                        }
                    )
                    print(
                        f"FAILED {key}/{variant}: {error}", file=sys.stderr, flush=True
                    )
                save_json(settings.output / "summary.json", results)
    if not args.plan:
        print(
            f"Finished: {len(results)} results, {failures} failures. "
            f"Report: {settings.output / 'summary.json'}",
            flush=True,
        )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
