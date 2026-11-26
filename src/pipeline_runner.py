import argparse
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import yaml
from datasets import Dataset, DatasetDict, load_from_disk

# Below just to test the pipeline
from base import TokenUsage
from src.controller import Controller
from src.datasets.dataset_downloader import DatasetDownloader
from src.experiments.multiple_choice import validate_accuracy_input
from src.experiments.text import validate_text_input
from src.factories.benchmarks import benchmark_menu
from src.factories.experiments import experiments_menu
from src.factories.model_runners import model_runner_menu
from src.factories.observers import observer_menu
from src.factories.quantizers import quantizer_menu
from src.models.config import TopLevelConfig
from src.models.model_downloader import ModelDownloader


def read_config(config_path: Path) -> TopLevelConfig:
    with config_path.open(encoding="utf-8") as stream:
        yaml_dict = yaml.safe_load(stream)
    config = TopLevelConfig(**yaml_dict)
    if not config.top_level_path.is_absolute():
        config.top_level_path = (
            config_path.resolve().parent / config.top_level_path
        ).resolve()
    return config


def download_model(config: TopLevelConfig) -> None:
    model = config.models[config.run.model]
    destination = config.top_level_path / config.paths.full_models / model.folder
    if destination.exists():
        logging.warning("Full model already exists; skipping download: %s", destination)
        return

    ModelDownloader().download(model, destination)


def download_datasets(config: TopLevelConfig) -> None:
    for dataset in config.datasets.values():
        destination = config.top_level_path / config.paths.datasets / dataset.folder
        if destination.exists():
            logging.warning(
                "Dataset already exists; skipping download: %s", destination
            )
            continue

        # Local JSON/CSV fixtures are supported for CPU smoke tests.
        data_files = (
            {
                split: str(config.top_level_path / path)
                for split, path in dataset.data_files.items()
            }
            if dataset.data_files is not None
            else None
        )
        downloaded = DatasetDownloader().download(dataset, data_files)
        downloaded.save_to_disk(str(destination))


def load_split(config: TopLevelConfig, name: str, split: str) -> Dataset:
    dataset = config.datasets[name]
    path = config.top_level_path / config.paths.datasets / dataset.folder
    loaded = load_from_disk(str(path))
    if not isinstance(loaded, DatasetDict):
        raise TypeError(f"Expected named dataset splits: {name}")
    selected = loaded[split]
    if not isinstance(selected, Dataset):
        raise TypeError(f"Expected a dataset: {name}/{split}")
    return selected


def first_row(dataset: Dataset) -> Mapping[str, object]:
    row: object = next(iter(dataset), None)
    if not isinstance(row, Mapping):
        raise ValueError("Expected a nonempty dataset containing row mappings")
    return cast(Mapping[str, object], row)


def validate_inputs(config: TopLevelConfig) -> None:
    # Preflight checks one row for each experiment input. Actual experiments
    # must also validate every row before its model call.
    for name, accuracy_input in config.experiments.accuracy.datasets.items():
        dataset = load_split(config, name, accuracy_input.split)
        validate_accuracy_input(first_row(dataset), accuracy_input.columns)

    for text_input in (
        config.experiments.perplexity,
        config.experiments.inference,
    ):
        dataset = load_split(config, text_input.dataset, text_input.split)
        validate_text_input(first_row(dataset), text_input)


# NOTE: We create a pipeline runner once we built the actual implementations.
def run_dummies() -> None:
    controller = Controller(
        model_runners={"dummy": model_runner_menu["dummy"]},
        experiments={"dummy": experiments_menu["dummy"]},
        benchmarks={"dummy": benchmark_menu["dummy"]},
        observer=observer_menu["dummy"],
        quantizers={"dummy": quantizer_menu["dummy"]},
    )

    controller.quantize_model(
        input_path="dummy_model",
        output_path="dummy_quantized_model",
        quantization_config={},
        quantizer="dummy",
    )

    for result in controller.run_experiment(
        model_path="dummy_model",
        input_path="dummy_input",
        output_path="dummy_results",
        experiment="dummy",
        model_runner="dummy",
    ):
        print(result)

    # DummyExperiment does not call the runner yet, so exercise it directly.
    model_output = controller.model_runners["dummy"].run(
        model="dummy_model",
        input_data="dummy_input",
        token_usage=TokenUsage(input_tokens=10, output_tokens=5),
    )

    for result in controller.run_benchmark(
        model_output=model_output,
        benchmark="dummy",
    ):
        print(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--modules", nargs="+", choices=["model", "datasets", "verify"], required=True
    )
    arguments = parser.parse_args()
    config = read_config(arguments.config)

    # Always execute requested modules in pipeline order, not argument order.
    if "model" in arguments.modules:
        download_model(config)
    if "datasets" in arguments.modules:
        download_datasets(config)
    if "verify" in arguments.modules:
        validate_inputs(config)


if __name__ == "__main__":
    main()
