import argparse
import hashlib
import importlib.metadata
import logging
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, PositiveInt

from src.datasets.dataset_downloader import DatasetDownloader
from src.models.config import TopLevelConfig
from src.models.model_downloader import ModelDownloader
from src.pipeline_runner import PipelineRunner
from src.utils import PathUtils


class ReproductionEnvironment(BaseModel):
    python: str
    torch: str
    cuda: str
    transformers: str
    accelerate: str
    datasets: str


class ReproductionSettings(BaseModel):
    output_path: Path
    prompt: str
    max_new_tokens: PositiveInt
    add_special_tokens: bool
    calibration_records: PositiveInt
    calibration_max_length: PositiveInt
    environment: ReproductionEnvironment


class ReproductionConfig(TopLevelConfig):
    # Script-only settings: production stages continue using their existing config.
    reproduction: ReproductionSettings


class SourceSettings(BaseModel):
    repository: Path
    url: str
    revision: str


ConfigT = TypeVar("ConfigT", bound=ReproductionConfig)


class ReproductionCLI:
    """Shared launch/input helpers, not a second pipeline or quantizer."""

    @staticmethod
    def read(config_type: type[ConfigT]) -> tuple[ConfigT, bool, bool]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument(
            "--restore",
            action="store_true",
            help="Load a saved repro artifact; never calibrate again",
        )
        parser.add_argument(
            "--prepare-source",
            action="store_true",
            help="Prepare pinned prototype source only; install no packages",
        )
        args = parser.parse_args()
        with args.config.open() as stream:
            config = config_type(**yaml.safe_load(stream))
        config.top_level_path = PathUtils.resolve(
            args.config.resolve().parent, config.top_level_path
        )
        return config, args.restore, args.prepare_source

    @staticmethod
    def validate_environment(
        config: ReproductionConfig, *, cuda_only: bool = False
    ) -> None:
        settings = config.reproduction.environment
        if ".".join(map(str, sys.version_info[:3])) != settings.python:
            raise RuntimeError(
                f"This repro requires Python {settings.python}; configure the actual CPU diagnostic version explicitly"
            )
        for name in ("torch", "transformers", "accelerate", "datasets"):
            if importlib.metadata.version(name).split("+")[0] != getattr(
                settings, name
            ):
                raise RuntimeError(
                    f"Installed {name} differs from the configured shared environment"
                )
        if config.model_loading is None:
            raise ValueError("model_loading settings are required")
        torch = import_module("torch")
        device = torch.device(config.model_loading.device)
        if cuda_only and device.type != "cuda":
            raise RuntimeError(
                "SpinQuant's prototype requires a real NVIDIA CUDA device; there is no CPU/MPS fallback"
            )
        if device.type == "cuda" and (
            not torch.cuda.is_available() or torch.version.cuda != settings.cuda
        ):
            raise RuntimeError("The configured shared CUDA runtime is unavailable")

    @staticmethod
    def inputs(config: ReproductionConfig) -> PipelineRunner:
        if config.experiments.quantization_cost is None:
            raise ValueError("Configure quantization_cost calibration input")
        selected = config.model_copy(deep=True)
        selected.run.datasets = [config.experiments.quantization_cost.dataset]
        runner = PipelineRunner(selected, ModelDownloader(), DatasetDownloader())
        runner.run(["model", "datasets"])
        return runner

    @staticmethod
    def output(config: ReproductionConfig, method: str, bits: int) -> Path:
        return PathUtils.resolve(
            config.top_level_path,
            config.reproduction.output_path / config.run.model / f"{method}_w{bits}a8",
        )

    @staticmethod
    def source(
        config: ReproductionConfig,
        settings: SourceSettings,
        patch: str,
        *,
        prepare: bool,
    ) -> Path:
        repository = PathUtils.resolve(config.top_level_path, settings.repository)
        asset = Path(__file__).parent / "reproduction_assets" / patch
        digest = hashlib.sha256(asset.read_bytes()).hexdigest()
        marker = repository / ".reproduction_source.yaml"
        expected = {"revision": settings.revision, "patch_sha256": digest}
        if prepare:
            if not repository.exists():
                repository.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["git", "clone", settings.url, str(repository)], check=True
                )
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(repository),
                        "checkout",
                        "--detach",
                        settings.revision,
                    ],
                    check=True,
                )
            if not marker.exists():
                revision = subprocess.check_output(
                    ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
                ).strip()
                if revision != settings.revision:
                    raise ValueError(
                        "Prototype source revision differs; select a fresh source folder"
                    )
                # Canonicalize tracked CRLF before applying the checked-in patch.
                for line in asset.read_text().splitlines():
                    if line.startswith("+++ b/"):
                        path = repository / line.removeprefix("+++ b/")
                        path.write_text(
                            "\n".join(
                                line.rstrip() for line in path.read_text().splitlines()
                            )
                            + "\n"
                        )
                subprocess.run(
                    ["git", "-C", str(repository), "apply", "--check", str(asset)],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(repository), "apply", str(asset)], check=True
                )
                marker.write_text(yaml.safe_dump(expected))
            else:
                logging.warning("Prototype source already prepared: %s", repository)
        if not marker.exists() or yaml.safe_load(marker.read_text()) != expected:
            raise ValueError(
                "Prepare the pinned prototype source with --prepare-source first"
            )
        revision = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != settings.revision:
            raise ValueError("Prepared prototype source revision changed")
        return repository

    @staticmethod
    def generate(
        model: Any, tokenizer: Any, device: str, settings: ReproductionSettings
    ) -> str:
        torch = import_module("torch")
        current = tokenizer(
            settings.prompt,
            return_tensors="pt",
            add_special_tokens=settings.add_special_tokens,
        ).input_ids.to(device)
        with torch.inference_mode():
            for _ in range(settings.max_new_tokens):
                logits = model(
                    input_ids=current,
                    attention_mask=torch.ones_like(current),
                    use_cache=False,
                    past_key_values=None,
                ).logits
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite reproduction logits")
                token = logits[:, -1].argmax(dim=-1, keepdim=True)
                current = torch.cat((current, token), dim=-1)
                if token.item() == tokenizer.eos_token_id:
                    break
        return str(tokenizer.decode(current[0], skip_special_tokens=True))
