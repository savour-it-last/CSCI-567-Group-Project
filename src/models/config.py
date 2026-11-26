from pathlib import Path

from pydantic import BaseModel

from src.datasets.datasets import DatasetConfig
from src.experiments.experiments import ExperimentsConfig


class PathsConfig(BaseModel):
    datasets: Path
    full_models: Path


class ModelConfig(BaseModel):
    source: str
    revision: str
    folder: Path
    allow_patterns: list[str]


class RunConfig(BaseModel):
    model: str


class TopLevelConfig(BaseModel):
    top_level_path: Path
    paths: PathsConfig
    run: RunConfig
    models: dict[str, ModelConfig]
    datasets: dict[str, DatasetConfig]
    experiments: ExperimentsConfig
