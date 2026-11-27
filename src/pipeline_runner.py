from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from base import BaseBenchmark
from src.benchmarks.accuracy import AccuracyInput, AccuracyRecord
from src.experiments.multiple_choice import AccuracyInputValidator
from src.experiments.text import TextInputValidator
from src.models.config import TopLevelConfig
from src.utils import ColumnUtils, PathUtils, RowUtils

if TYPE_CHECKING:
    from datasets import Dataset

    from src.datasets.dataset_downloader import DatasetDownloader
    from src.models.model_downloader import ModelDownloader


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
        from datasets import Dataset, DatasetDict, load_from_disk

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


class BenchmarkPipelineRunner:
    """Read saved data, invoke the production benchmark, and write its results."""

    def __init__(self, config: TopLevelConfig, benchmark: BaseBenchmark) -> None:
        self.config = config
        self.benchmark = benchmark

    def run_accuracy(self) -> None:
        stage = self.config.benchmarks
        if stage is None:
            raise ValueError(
                "Accuracy benchmarking requires the benchmarks config section"
            )
        config = stage.accuracy
        source = PathUtils.resolve(self.config.top_level_path, stage.input_path)
        destination = PathUtils.resolve(
            self.config.top_level_path, stage.output_path / config.output_file
        )
        if destination.exists():
            if not stage.skip_existing_outputs:
                raise FileExistsError(destination)
            logging.warning(
                "Benchmark output already exists; skipping: %s", destination
            )
            return
        if destination.suffix.lower() != ".csv":
            raise ValueError("Benchmark output_file must end in .csv")
        if not config.input_files:
            raise ValueError("Accuracy requires input_files")

        columns: dict[str, str] = config.columns.model_dump()
        records: list[AccuracyRecord] = []
        for filename in config.input_files:
            path = PathUtils.resolve(source, filename)
            if path.suffix.lower() != ".csv":
                raise ValueError("Accuracy input files must end in .csv")
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                ColumnUtils.validate_headers(reader.fieldnames, columns.values())
                for row in reader:
                    records.append(
                        AccuracyRecord.model_validate(ColumnUtils.map_row(row, columns))
                    )
        rows = list(self.benchmark.run(AccuracyInput(config=config, records=records)))
        if not rows:
            raise ValueError("Accuracy benchmark returned no results")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also prevents accidental overwrite between checks.
        with destination.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


class PipelineCLI:
    """Translate command-line selections into one pipeline invocation."""

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument(
            "--modules",
            nargs="+",
            choices=["model", "datasets", "verify", "accuracy"],
            required=True,
        )
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        if any(
            module in arguments.modules for module in ("model", "datasets", "verify")
        ):
            from src.datasets.dataset_downloader import DatasetDownloader
            from src.models.model_downloader import ModelDownloader

            runner = PipelineRunner(config, ModelDownloader(), DatasetDownloader())
            runner.run(arguments.modules)
        if "accuracy" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["accuracy"]
            )
            benchmark_runner.run_accuracy()


if __name__ == "__main__":
    PipelineCLI().run()
