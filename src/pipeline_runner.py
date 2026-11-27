from __future__ import annotations

import argparse
import csv
import logging
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from base import BaseBenchmark
from src.benchmarks.accuracy import AccuracyInput, AccuracyRecord
from src.benchmarks.inference import InferenceInput, InferenceRecord
from src.benchmarks.perplexity import PerplexityInput, PerplexityRecord
from src.benchmarks.quantization_cost import (
    QuantizationCostInput,
    QuantizationCostRecord,
)
from src.benchmarks.slmq_infer import InferenceScoreInput, InferenceScoreRecord
from src.benchmarks.slmq_perf import (
    PerformanceInput,
    PerformancePerplexityRecord,
    PerformanceRecord,
)
from src.benchmarks.slmq_quant import QuantizationScoreInput, QuantizationScoreRecord
from src.experiments.multiple_choice import AccuracyInputValidator
from src.experiments.text import TextInputValidator
from src.models.base import ModelBundle
from src.models.config import TopLevelConfig
from src.models.model_loader import HuggingFaceModelLoader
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


class ModelLoadingPipelineRunner:
    """Resolve and check saved paths, then return the loader's typed bundle."""

    def __init__(self, config: TopLevelConfig, loader: HuggingFaceModelLoader) -> None:
        self.config = config
        self.loader = loader

    def run(self) -> ModelBundle:
        settings = self.config.model_loading
        if settings is None:
            raise ValueError("Model loading requires the model_loading config section")
        selected = self.config.models[self.config.run.model]
        checkpoint = PathUtils.resolve(
            self.config.top_level_path,
            settings.checkpoint_path
            if settings.checkpoint_path is not None
            else self.config.paths.full_models / selected.folder,
        )
        tokenizer = (
            PathUtils.resolve(self.config.top_level_path, settings.tokenizer_path)
            if settings.tokenizer_path is not None
            else checkpoint
        )
        for path in (checkpoint, tokenizer):
            if not path.exists():
                raise FileNotFoundError(path)
            if not path.is_dir():
                raise NotADirectoryError(
                    f"Expected a Hugging Face checkpoint directory: {path}"
                )
        return self.loader.load(checkpoint, tokenizer, settings)


class BenchmarkPipelineRunner:
    """Read saved data, invoke the production benchmark, and write its results."""

    def __init__(self, config: TopLevelConfig, benchmark: BaseBenchmark) -> None:
        self.config = config
        self.benchmark = benchmark

    def _output_path(self, output_file: Path) -> Path | None:
        stage = self.config.benchmarks
        if stage is None:
            raise ValueError("Benchmarking requires the benchmarks config section")
        destination = PathUtils.resolve(
            self.config.top_level_path, stage.output_path / output_file
        )
        if destination.exists():
            if not stage.skip_existing_outputs:
                raise FileExistsError(destination)
            logging.warning(
                "Benchmark output already exists; skipping: %s", destination
            )
            return None
        if destination.suffix.lower() != ".csv":
            raise ValueError("Benchmark output_file must end in .csv")
        return destination

    def _read_rows(
        self, input_files: list[Path], columns: dict[str, str]
    ) -> Generator[dict[str, object], None, None]:
        stage = self.config.benchmarks
        if stage is None:
            raise ValueError("Benchmarking requires the benchmarks config section")
        if not input_files:
            raise ValueError("Benchmark requires input_files")
        source = PathUtils.resolve(self.config.top_level_path, stage.input_path)
        for filename in input_files:
            path = PathUtils.resolve(source, filename)
            if path.suffix.lower() != ".csv":
                raise ValueError("Benchmark input files must end in .csv")
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                ColumnUtils.validate_headers(reader.fieldnames, columns.values())
                for row in reader:
                    yield ColumnUtils.map_row(row, columns)

    @staticmethod
    def _write_results(destination: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            raise ValueError("Benchmark returned no results")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also prevents accidental overwrite between checks.
        with destination.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def run_accuracy(self) -> None:
        stage = self.config.benchmarks
        if stage is None or stage.accuracy is None:
            raise ValueError("Accuracy benchmarking requires benchmarks.accuracy")
        config = stage.accuracy
        destination = self._output_path(config.output_file)
        if destination is None:
            return
        records = [
            AccuracyRecord.model_validate(row)
            for row in self._read_rows(config.input_files, config.columns.model_dump())
        ]
        rows = list(self.benchmark.run(AccuracyInput(config=config, records=records)))
        self._write_results(destination, rows)

    def run_perplexity(self) -> None:
        stage = self.config.benchmarks
        if stage is None or stage.perplexity is None:
            raise ValueError("Perplexity benchmarking requires benchmarks.perplexity")
        config = stage.perplexity
        destination = self._output_path(config.output_file)
        if destination is None:
            return
        records = [
            PerplexityRecord.model_validate(row)
            for row in self._read_rows(config.input_files, config.columns.model_dump())
        ]
        rows = list(self.benchmark.run(PerplexityInput(config=config, records=records)))
        self._write_results(destination, rows)

    def run_inference(self) -> None:
        stage = self.config.benchmarks
        if stage is None or stage.inference is None:
            raise ValueError("Inference benchmarking requires benchmarks.inference")
        config = stage.inference
        destination = self._output_path(config.output_file)
        if destination is None:
            return
        records = [
            InferenceRecord.model_validate(row)
            for row in self._read_rows(config.input_files, config.columns.model_dump())
        ]
        rows = list(self.benchmark.run(InferenceInput(config=config, records=records)))
        self._write_results(destination, rows)

    def run_quantization_cost(self) -> None:
        stage = self.config.benchmarks
        if stage is None or stage.quantization_cost is None:
            raise ValueError("Quantization cost requires benchmarks.quantization_cost")
        config = stage.quantization_cost
        destination = self._output_path(config.output_file)
        if destination is None:
            return
        records = [
            QuantizationCostRecord.model_validate(row)
            for row in self._read_rows(config.input_files, config.columns.model_dump())
        ]
        rows = list(
            self.benchmark.run(QuantizationCostInput(config=config, records=records))
        )
        self._write_results(destination, rows)

    def run_slmq_perf(self) -> None:
        stage = self.config.benchmarks
        if stage is None or stage.slmq_perf is None:
            raise ValueError("SLMQ_perf requires benchmarks.slmq_perf")
        config = stage.slmq_perf
        destination = self._output_path(config.output_file)
        if destination is None:
            return
        records = [
            PerformanceRecord.model_validate(row)
            for row in self._read_rows(config.input_files, config.columns.model_dump())
        ]
        perplexity_records = (
            [
                PerformancePerplexityRecord.model_validate(row)
                for row in self._read_rows(
                    config.perplexity.input_files,
                    config.perplexity.columns.model_dump(),
                )
            ]
            if config.perplexity is not None
            else []
        )
        rows = list(
            self.benchmark.run(
                PerformanceInput(
                    config=config,
                    records=records,
                    perplexity_records=perplexity_records,
                )
            )
        )
        self._write_results(destination, rows)

    def run_slmq_infer(self) -> None:
        stage = self.config.benchmarks
        if stage is None or stage.slmq_infer is None:
            raise ValueError("SLMQ_infer requires benchmarks.slmq_infer")
        config = stage.slmq_infer
        destination = self._output_path(config.output_file)
        if destination is None:
            return
        records = [
            InferenceScoreRecord.model_validate(row)
            for row in self._read_rows(config.input_files, config.columns.model_dump())
        ]
        rows = list(
            self.benchmark.run(InferenceScoreInput(config=config, records=records))
        )
        self._write_results(destination, rows)

    def run_slmq_quant(self) -> None:
        stage = self.config.benchmarks
        if stage is None or stage.slmq_quant is None:
            raise ValueError("SLMQ_quant requires benchmarks.slmq_quant")
        config = stage.slmq_quant
        destination = self._output_path(config.output_file)
        if destination is None:
            return
        records = [
            QuantizationScoreRecord.model_validate(row)
            for row in self._read_rows(config.input_files, config.columns.model_dump())
        ]
        rows = list(
            self.benchmark.run(QuantizationScoreInput(config=config, records=records))
        )
        self._write_results(destination, rows)


class PipelineCLI:
    """Translate command-line selections into one pipeline invocation."""

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument(
            "--modules",
            nargs="+",
            choices=[
                "model",
                "load",
                "datasets",
                "verify",
                "accuracy",
                "perplexity",
                "inference",
                "quantization_cost",
                "slmq_perf",
                "slmq_infer",
                "slmq_quant",
            ],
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
        if "load" in arguments.modules:
            bundle = ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
            print(
                f"Loaded {bundle.checkpoint_path} on {bundle.device} as {bundle.dtype}; no inference performed"
            )
        if "accuracy" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["accuracy"]
            )
            benchmark_runner.run_accuracy()
        if "perplexity" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["perplexity"]
            )
            benchmark_runner.run_perplexity()
        if "inference" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["inference"]
            )
            benchmark_runner.run_inference()
        if "quantization_cost" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["quantization_cost"]
            )
            benchmark_runner.run_quantization_cost()
        if "slmq_perf" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["slmq_perf"]
            )
            benchmark_runner.run_slmq_perf()
        if "slmq_infer" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["slmq_infer"]
            )
            benchmark_runner.run_slmq_infer()
        if "slmq_quant" in arguments.modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["slmq_quant"]
            )
            benchmark_runner.run_slmq_quant()


if __name__ == "__main__":
    PipelineCLI().run()
