import argparse
import logging
from pathlib import Path

import yaml
from datasets import Dataset, DatasetDict, load_from_disk

from src.datasets.dataset_downloader import DatasetDownloader
from src.experiments.multiple_choice import AccuracyInputValidator
from src.experiments.text import TextInputValidator
from src.models.config import TopLevelConfig
from src.models.model_downloader import ModelDownloader
from src.utils import PathUtils, RowUtils


class PipelineRunner:
    """Coordinate acquisition and own configuration/dataset file I/O."""

    def __init__(
        self,
        config: TopLevelConfig,
        model_downloader: ModelDownloader,
        dataset_downloader: DatasetDownloader,
    ) -> None:
        self.config = config
        self.model_downloader = model_downloader
        self.dataset_downloader = dataset_downloader

    @staticmethod
    def read_config(config_path: Path) -> TopLevelConfig:
        with config_path.open(encoding="utf-8") as stream:
            yaml_dict = yaml.safe_load(stream)
        config = TopLevelConfig(**yaml_dict)
        config.top_level_path = PathUtils.resolve(
            config_path.resolve().parent, config.top_level_path
        )
        return config

    def download_model(self) -> None:
        model = self.config.models[self.config.run.model]
        destination = PathUtils.resolve(
            self.config.top_level_path, self.config.paths.full_models / model.folder
        )
        if destination.exists():
            logging.warning(
                "Full model already exists; skipping download: %s", destination
            )
            return
        self.model_downloader.download(model, destination)

    def download_datasets(self) -> None:
        for dataset in self.config.datasets.values():
            destination = PathUtils.resolve(
                self.config.top_level_path, self.config.paths.datasets / dataset.folder
            )
            if destination.exists():
                logging.warning(
                    "Dataset already exists; skipping download: %s", destination
                )
                continue

            data_files = (
                {
                    split: str(
                        PathUtils.resolve(self.config.top_level_path, Path(path))
                    )
                    for split, path in dataset.data_files.items()
                }
                if dataset.data_files is not None
                else None
            )
            downloaded = self.dataset_downloader.download(dataset, data_files)
            downloaded.save_to_disk(str(destination))

    def load_split(self, name: str, split: str) -> Dataset:
        dataset = self.config.datasets[name]
        path = PathUtils.resolve(
            self.config.top_level_path, self.config.paths.datasets / dataset.folder
        )
        loaded = load_from_disk(str(path))
        if not isinstance(loaded, DatasetDict):
            raise TypeError(f"Expected named dataset splits: {name}")
        selected = loaded[split]
        if not isinstance(selected, Dataset):
            raise TypeError(f"Expected a dataset: {name}/{split}")
        return selected

    def validate_inputs(self) -> None:
        # Preflight checks one row. Experiments must validate each row before a call.
        for name, accuracy_input in self.config.experiments.accuracy.datasets.items():
            dataset = self.load_split(name, accuracy_input.split)
            AccuracyInputValidator.validate(
                RowUtils.first(dataset), accuracy_input.columns
            )

        for text_input in (
            self.config.experiments.perplexity,
            self.config.experiments.inference,
        ):
            dataset = self.load_split(text_input.dataset, text_input.split)
            TextInputValidator.validate(RowUtils.first(dataset), text_input)

    def run(self, modules: list[str]) -> None:
        # Execute requested modules in pipeline order, not argument order.
        if "model" in modules:
            self.download_model()
        if "datasets" in modules:
            self.download_datasets()
        if "verify" in modules:
            self.validate_inputs()


class PipelineCLI:
    """Translate command-line selections into one pipeline invocation."""

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument(
            "--modules",
            nargs="+",
            choices=["model", "datasets", "verify"],
            required=True,
        )
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        runner = PipelineRunner(config, ModelDownloader(), DatasetDownloader())
        runner.run(arguments.modules)


if __name__ == "__main__":
    PipelineCLI().run()
