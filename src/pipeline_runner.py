from __future__ import annotations

import argparse
import csv
import logging
import os
from collections.abc import Generator, Iterable, Mapping
from datetime import datetime
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args
from uuid import uuid4

import yaml

from base import BaseBenchmark, BaseModelRunner
from src.benchmarks.accuracy import AccuracyInput, AccuracyRecord
from src.benchmarks.inference import (
    InferenceBenchmarkConfig,
    InferenceInput,
    InferenceRecord,
)
from src.benchmarks.perplexity import PerplexityInput, PerplexityRecord
from src.benchmarks.quantization_cost import (
    QuantizationCostBenchmarkConfig,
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
from src.controller import EntryController
from src.experiments.inference import (
    InferenceCallResult,
    InferenceEntry,
    InferenceExperiment,
    InferencePhase,
)
from src.experiments.multiple_choice import (
    AccuracyCallResult,
    AccuracyChoiceEntry,
    AccuracyEntryBuilder,
    AccuracyExecutionConfig,
    AccuracyExperiment,
    AccuracyInputValidator,
)
from src.experiments.perplexity import (
    PerplexityCallResult,
    PerplexityEntryBuilder,
    PerplexityExperiment,
    PerplexityWindowEntry,
)
from src.experiments.quantization_cost import (
    QuantizationCostCallResult,
    QuantizationCostEntry,
    QuantizationCostExperiment,
)
from src.experiments.text import TextCorpusTokenizer, TextInputValidator
from src.model_runners.forward import ForwardModelRunner
from src.model_runners.likelihood import LikelihoodModelRunner
from src.model_runners.quantization import QuantizationModelRunner
from src.models.base import BaseCallObserver, ModelBundle, ResultT
from src.models.benchmark import ProcessRSSRecord, RunIdentity
from src.models.config import PipelineModule, TopLevelConfig
from src.models.model_loader import HuggingFaceModelLoader
from src.models.observation import ObservationColumns, ObservationMetrics
from src.observers.environment import EnvironmentObserver, ObservationSettings
from src.pipelines.observation import (
    GrowingCSVWriter,
    ObservationMetadataPipelineRunner,
)
from src.utils import ColumnUtils, PathUtils, RowUtils, SignatureUtils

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

    def dataset_names(self) -> list[str]:
        selected = self.config.run.datasets
        return list(self.config.datasets) if selected is None else selected

    def download_datasets(self) -> None:
        for name in self.dataset_names():
            dataset = self.config.datasets[name]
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
            if name not in self.dataset_names():
                continue
            dataset = self.load_split(name, accuracy_input.split)
            AccuracyInputValidator.validate(
                RowUtils.first(dataset), accuracy_input.columns
            )

        for text_input in (
            self.config.experiments.perplexity,
            self.config.experiments.inference,
        ):
            if text_input.dataset not in self.dataset_names():
                continue
            dataset = self.load_split(text_input.dataset, text_input.split)
            TextInputValidator.validate(RowUtils.first(dataset), text_input)

    def run(self, modules: list[str]) -> None:
        # Execute requested modules in pipeline order, not argument order.
        if "model" in modules:
            self.download_model()
        if "datasets" in modules:
            self.download_datasets()
        if "dataset_subset" in modules:
            from src.pipelines.dataset_subset import DatasetSubsetPipelineRunner

            DatasetSubsetPipelineRunner(self.config).run()
        if "verify" in modules:
            self.validate_inputs()


class ModelLoadingPipelineRunner:
    """Resolve and check saved paths, then return the loader's typed bundle."""

    def __init__(self, config: TopLevelConfig, loader: HuggingFaceModelLoader) -> None:
        self.config = config
        self.loader = loader

    @staticmethod
    def signature(config: TopLevelConfig) -> dict[str, object]:
        if config.model_loading is None:
            raise ValueError("Model loading settings are required")
        # Preserve signatures of existing full-model results from before quantization.
        values: dict[str, object] = config.model_loading.model_dump(
            mode="json",
            exclude={"quantized_path"}
            if config.model_loading.quantized_path is None
            else set(),
        )
        if config.model_loading.quantized_path is not None:
            from src.factories.quantization_pipelines import QuantizationPipelineFactory

            if config.quantization is None:
                raise ValueError("Quantized loading requires quantization settings")
            values["quantization"] = config.quantization.model_dump(mode="json")
            values["calibration"] = QuantizationPipelineFactory.create(
                config
            ).calibration.model_dump(mode="json")
            values["quantizer_source"] = QuantizationPipelineFactory.create(
                config
            ).source_identity()
        return values

    def paths(self) -> tuple[Path, Path]:
        if (
            self.config.model_loading is not None
            and self.config.model_loading.quantized_path is not None
        ):
            from src.factories.quantization_pipelines import QuantizationPipelineFactory

            path = QuantizationPipelineFactory.create(self.config).ensure()
            return path, path
        return self.full_paths()

    def full_paths(self) -> tuple[Path, Path]:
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
        return checkpoint, tokenizer

    def run(self) -> ModelBundle:
        if (
            self.config.model_loading is not None
            and self.config.model_loading.quantized_path is not None
        ):
            from src.factories.quantization_pipelines import QuantizationPipelineFactory

            return QuantizationPipelineFactory.create(self.config).run()
        return self.load_full()

    def load_full(self) -> ModelBundle:
        settings = self.config.model_loading
        if settings is None:
            raise ValueError("Model loading requires model_loading config")
        checkpoint, tokenizer = self.full_paths()
        return self.loader.load(checkpoint, tokenizer, settings)


class ExperimentCSV:
    """Shared experiment CSV I/O; kept at the pipeline boundary."""

    @staticmethod
    def header(result_type: type[ResultT], aliases: dict[str, str]) -> list[str]:
        fields = [aliases.get(name, name) for name in result_type.model_fields]
        for phase in ("start", "end"):
            fields.append(f"{phase}_timestamp")
            fields.extend(
                f"{phase}_{name}"
                for name in ObservationMetrics.model_fields
                if name != "phase"
            )
        ColumnUtils.validate_headers(fields, [])
        if any(not name for name in fields):
            raise ValueError("Output column names must be nonempty")
        if any(ObservationColumns.is_sample_column(name) for name in fields):
            raise ValueError("Output mapping uses a reserved observation sample column")
        return fields

    @staticmethod
    def read(
        path: Path,
        result_type: type[ResultT],
        aliases: dict[str, str],
        header: list[str],
        signature: str,
    ) -> dict[str, ResultT]:
        saved: dict[str, ResultT] = {}
        if not path.exists():
            return saved
        with path.open("rb") as raw:
            if raw.seek(0, os.SEEK_END) == 0:
                raise ValueError("Saved experiment CSV is empty")
            raw.seek(-1, os.SEEK_END)
            if raw.read(1) != b"\n":
                raise ValueError(
                    "Saved CSV has an incomplete tail; inspect it before resuming"
                )
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            ColumnUtils.validate_headers(reader.fieldnames, header)
            actual = reader.fieldnames or []
            if actual[: len(header)] != header or any(
                not ObservationColumns.is_sample_column(name)
                for name in actual[len(header) :]
            ):
                raise ValueError("Existing experiment CSV schema differs")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Malformed or incomplete saved experiment CSV row")
                mapped = {
                    name: row[aliases.get(name, name)]
                    for name in result_type.model_fields
                }
                result = result_type.model_validate(mapped)
                if mapped["run_signature"] != signature:
                    raise ValueError(
                        "Saved run settings or dataset differ; use a new output file"
                    )
                call_id = str(mapped["call_id"])
                if call_id in saved:
                    raise ValueError(f"Duplicate saved call ID: {call_id}")
                saved[call_id] = result
        return saved

    @staticmethod
    def row(
        result: ResultT,
        observations: dict[datetime, ObservationMetrics],
        aliases: dict[str, str],
        settings: ObservationSettings,
    ) -> dict[str, object]:
        row: dict[str, object] = {
            aliases.get(name, name): value
            for name, value in result.model_dump().items()
        }
        phases: set[str] = set()
        for timestamp, observation in observations.items():
            values = observation.model_dump()
            phase = values.pop("phase", None)
            if phase == "sample":
                label = (
                    "second" if settings.sampling_interval_seconds == 1.0 else "sample"
                )
                prefix = f"{label}_{observation.sample_index}"
                fields = observation.model_dump()
                fields["timestamp"] = timestamp.isoformat()
                for name in ObservationColumns.selected(settings.metrics):
                    column = f"{prefix}_{name}"
                    if column in row:
                        raise ValueError(
                            f"Sample column collides with a result column: {column}"
                        )
                    row[column] = fields[name]
                continue
            if phase not in {"start", "end"} or phase in phases:
                raise ValueError(
                    "Expected unique start/end observations for every call"
                )
            phases.add(phase)
            if phase == "end" and values.get("call_cpu_usage") is not None:
                # Preserve the existing per-call CPU summary; raw sample rows
                # retain interval CPU percentages independently.
                values["cpu_usage"] = values["call_cpu_usage"]
            row[f"{phase}_timestamp"] = timestamp.isoformat()
            row.update({f"{phase}_{name}": value for name, value in values.items()})
        if phases != {"start", "end"}:
            raise ValueError("Every call requires start and end observations")
        return row


class AccuracyPipelineRunner:
    """Own dataset/result I/O and resume state; persist each successful call."""

    def __init__(
        self,
        config: TopLevelConfig,
        datasets: PipelineRunner,
        model_runner: BaseModelRunner,
        observer: BaseCallObserver,
    ) -> None:
        self.config = config
        self.datasets = datasets
        self.model_runner = model_runner
        self.observer = observer

    def _pending(
        self,
        dataset: Dataset,
        settings: AccuracyExecutionConfig,
        saved: dict[str, AccuracyCallResult],
        signature: str,
    ) -> Generator[AccuracyChoiceEntry, None, None]:
        source = self.config.experiments.accuracy.datasets[settings.dataset]
        identity = RunIdentity(
            model=self.config.run.model,
            variant=settings.variant,
            dataset=settings.dataset,
            split=source.split,
            protocol_id=settings.protocol_id,
        )
        processed = 0
        seen: set[str] = set()
        for ordinal in range(len(dataset)):
            if settings.record_limit is not None and processed >= settings.record_limit:
                return
            raw = dataset[ordinal]
            if not isinstance(raw, Mapping):
                raise TypeError("Expected a dataset row mapping")
            entries = list(
                AccuracyEntryBuilder.choices(
                    cast(Mapping[str, object], raw),
                    ordinal,
                    identity,
                    source.columns,
                    settings,
                    signature,
                    source.prompt,
                    source.preprocessing,
                )
            )
            question_id = entries[0].entry_id
            if question_id in seen and source.preprocessing == "hellaswag":
                # HellaSwag's ind identifies a source, not a unique question.
                # Keep first-occurrence IDs so existing partial CSVs resume;
                # distinguish later questions by their fingerprinted row order.
                question_id = f"{question_id}:row:{ordinal}"
                entries = [
                    entry.model_copy(
                        update={
                            "entry_id": question_id,
                            "call_id": f"{question_id}:choice:{entry.choice_index}",
                        }
                    )
                    for entry in entries
                ]
            if question_id in seen:
                raise ValueError(f"Duplicate source question ID: {question_id}")
            seen.add(question_id)
            for entry in entries:
                if entry.call_id in saved:
                    previous = saved[entry.call_id]
                    if any(
                        getattr(previous, name) != value
                        for name, value in entry.model_dump(
                            exclude={"choice_text"}
                        ).items()
                    ) or previous.choice_characters != len(entry.choice_text):
                        raise ValueError(
                            f"Saved call does not match source entry: {entry.call_id}"
                        )
            pending = [entry for entry in entries if entry.call_id not in saved]
            if not pending:
                logging.warning("Question already complete; skipping: %s", question_id)
                continue
            processed += 1
            for entry in entries:
                if entry.call_id in saved:
                    logging.warning(
                        "Choice call already saved; skipping: %s", entry.call_id
                    )
                    continue
                yield entry

    def run(self, bundle: ModelBundle | None = None) -> None:
        settings = self.config.experiments.accuracy.execution
        if settings is None or self.config.model_loading is None:
            raise ValueError(
                "Accuracy execution and model_loading settings are required"
            )
        path = PathUtils.resolve(self.config.top_level_path, settings.output_file)
        if path.suffix.lower() != ".csv":
            raise ValueError("Accuracy experiment output must end in .csv")
        if path.exists() and not settings.skip_completed_calls:
            raise FileExistsError(path)
        source = self.config.experiments.accuracy.datasets[settings.dataset]
        dataset = self.datasets.load_split(settings.dataset, source.split)
        if len(dataset) == 0:
            raise ValueError("Accuracy source dataset is empty")
        fingerprint = getattr(dataset, "_fingerprint", None)
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Saved dataset fingerprint is required for safe resume")
        signature = SignatureUtils.digest(
            {
                "model": self.config.models[self.config.run.model].model_dump(
                    mode="json"
                ),
                "loading": ModelLoadingPipelineRunner.signature(self.config),
                "columns": source.columns.model_dump(
                    mode="json",
                    exclude={
                        name
                        for name in ("context_end", "activity")
                        if getattr(source.columns, name) is None
                    },
                ),
                **(
                    {"preprocessing": source.preprocessing}
                    if source.preprocessing != "none"
                    else {}
                ),
                **(
                    {"prompt": source.prompt.model_dump(mode="json")}
                    if source.prompt is not None
                    else {}
                ),
                "dataset_fingerprint": fingerprint,
                "execution": settings.model_dump(
                    mode="json",
                    exclude={
                        "record_limit",
                        "skip_completed_calls",
                        "output_file",
                        "output_columns",
                    },
                ),
            }
        )
        aliases: dict[str, str] = settings.output_columns.model_dump()
        header = ExperimentCSV.header(AccuracyCallResult, aliases)
        saved = ExperimentCSV.read(path, AccuracyCallResult, aliases, header, signature)
        entries = self._pending(dataset, settings, saved, signature)
        first = next(entries, None)
        if first is None:
            logging.warning("No pending accuracy questions; model loading skipped")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = GrowingCSVWriter(path, header)
        if bundle is None:
            bundle = ModelLoadingPipelineRunner(
                self.config, HuggingFaceModelLoader()
            ).run()
        ObservationMetadataPipelineRunner.write(
            self.config, path, settings.observer, self.observer, bundle
        )
        experiment = AccuracyExperiment(settings.scoring)
        controller = EntryController(self.observer)
        for observed in controller.run_entries(
            chain([first], entries), experiment, bundle, self.model_runner
        ):
            writer.write(
                ExperimentCSV.row(
                    observed.result, observed.observations, aliases, settings.observer
                )
            )
            saved[observed.result.call_id] = observed.result
            logging.info("Saved accuracy call: %s", observed.result.call_id)


class PerplexityPipelineRunner:
    """Read the shared text corpus and durably save one observed window per call."""

    def __init__(
        self,
        config: TopLevelConfig,
        datasets: PipelineRunner,
        model_runner: BaseModelRunner,
        observer: BaseCallObserver,
    ) -> None:
        self.config, self.datasets = config, datasets
        self.model_runner, self.observer = model_runner, observer

    def run(self, bundle: ModelBundle | None = None) -> None:
        source = self.config.experiments.perplexity
        settings = source.execution
        loading = self.config.model_loading
        if settings is None or loading is None:
            raise ValueError(
                "Perplexity execution and model_loading settings are required"
            )
        path = PathUtils.resolve(self.config.top_level_path, settings.output_file)
        if path.suffix.lower() != ".csv":
            raise ValueError("Perplexity experiment output must end in .csv")
        if path.exists() and not settings.skip_completed_calls:
            raise FileExistsError(path)
        dataset = self.datasets.load_split(source.dataset, source.split)
        fingerprint = getattr(dataset, "_fingerprint", None)
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Saved dataset fingerprint is required for safe resume")
        signature = SignatureUtils.digest(
            {
                "model": self.config.models[self.config.run.model].model_dump(
                    mode="json"
                ),
                "loading": ModelLoadingPipelineRunner.signature(self.config),
                "dataset_fingerprint": fingerprint,
                "source": source.model_dump(mode="json", exclude={"execution"}),
                "execution": settings.model_dump(
                    mode="json",
                    exclude={
                        "record_limit",
                        "skip_completed_calls",
                        "output_file",
                        "output_columns",
                    },
                ),
            }
        )
        aliases: dict[str, str] = settings.output_columns.model_dump()
        header = ExperimentCSV.header(PerplexityCallResult, aliases)
        saved = ExperimentCSV.read(
            path, PerplexityCallResult, aliases, header, signature
        )
        loader = ModelLoadingPipelineRunner(self.config, HuggingFaceModelLoader())
        if bundle is None:
            _, tokenizer_path = loader.paths()
            tokenizer = HuggingFaceModelLoader.load_tokenizer(tokenizer_path, loading)
        else:
            tokenizer = bundle.tokenizer
        # Read and validate original shared inputs here; no intermediary corpus file.
        texts: list[str] = []
        for raw in dataset:
            if not isinstance(raw, Mapping):
                raise TypeError("Expected a text dataset row mapping")
            text = RowUtils.read_column(raw, source.text_column)
            if not isinstance(text, str):
                raise ValueError("The configured text column must contain text")
            texts.append(text)
        tokens = PerplexityEntryBuilder.tokenize(texts, tokenizer, settings)
        identity = RunIdentity(
            model=self.config.run.model,
            variant=settings.variant,
            dataset=source.dataset,
            split=source.split,
            protocol_id=settings.protocol_id,
        )
        entries = self._pending(
            PerplexityEntryBuilder.windows(tokens, identity, settings, signature),
            saved,
            settings.record_limit,
        )
        first = next(entries, None)
        if first is None:
            if not saved:
                raise ValueError(
                    "No scoreable perplexity windows; check corpus length and remainder policy"
                )
            logging.warning("No pending perplexity windows; model loading skipped")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = GrowingCSVWriter(path, header)
        if bundle is None:
            bundle = loader.run()
        ObservationMetadataPipelineRunner.write(
            self.config, path, settings.observer, self.observer, bundle
        )
        controller = EntryController(self.observer)
        experiment = PerplexityExperiment(settings.scoring)
        for observed in controller.run_entries(
            chain([first], entries), experiment, bundle, self.model_runner
        ):
            writer.write(
                ExperimentCSV.row(
                    observed.result, observed.observations, aliases, settings.observer
                )
            )
            logging.info("Saved perplexity call: %s", observed.result.call_id)

    @staticmethod
    def _pending(
        entries: Iterable[PerplexityWindowEntry],
        saved: dict[str, PerplexityCallResult],
        limit: int | None,
    ) -> Generator[PerplexityWindowEntry, None, None]:
        processed = 0
        for entry in entries:
            if entry.call_id in saved:
                previous = saved[entry.call_id]
                if (
                    any(
                        getattr(previous, name) != value
                        for name, value in entry.model_dump(
                            exclude={"token_ids"}
                        ).items()
                    )
                    or previous.scored_tokens != len(entry.token_ids) - 1
                ):
                    raise ValueError(
                        f"Saved call does not match source window: {entry.call_id}"
                    )
                logging.warning("Window already complete; skipping: %s", entry.entry_id)
                continue
            if limit is not None and processed >= limit:
                return
            processed += 1
            yield entry


class InferencePipelineRunner:
    """Own fixed-input selection, profiling metadata, per-process warmups, and CSV I/O."""

    def __init__(
        self,
        config: TopLevelConfig,
        datasets: PipelineRunner,
        model_runner: BaseModelRunner,
        observer: BaseCallObserver,
    ) -> None:
        self.config, self.datasets = config, datasets
        self.model_runner, self.observer = model_runner, observer

    def run(self, bundle: ModelBundle | None = None) -> None:
        source = self.config.experiments.inference
        settings = source.execution
        loading = self.config.model_loading
        if settings is None or loading is None:
            raise ValueError(
                "Inference execution and model_loading settings are required"
            )
        if settings.output_columns.session_id is None:
            raise ValueError("Inference output must map session_id for restart warmups")
        path = PathUtils.resolve(self.config.top_level_path, settings.output_file)
        if path.suffix.lower() != ".csv":
            raise ValueError("Inference output must end in .csv")
        if path.exists() and not settings.skip_completed_calls:
            raise FileExistsError(path)
        dataset = self.datasets.load_split(source.dataset, source.split)
        fingerprint = getattr(dataset, "_fingerprint", None)
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Saved dataset fingerprint is required for safe resume")
        signature = SignatureUtils.digest(
            {
                "model": self.config.models[self.config.run.model].model_dump(
                    mode="json"
                ),
                "loading": ModelLoadingPipelineRunner.signature(self.config),
                "dataset_fingerprint": fingerprint,
                "source": source.model_dump(mode="json", exclude={"execution"}),
                "execution": settings.model_dump(
                    mode="json",
                    exclude={
                        "record_limit",
                        "skip_completed_calls",
                        "output_file",
                        "output_columns",
                    },
                ),
            }
        )
        aliases: dict[str, str] = settings.output_columns.model_dump(exclude_none=True)
        header = ExperimentCSV.header(InferenceCallResult, aliases)
        saved = ExperimentCSV.read(
            path, InferenceCallResult, aliases, header, signature
        )
        measured = sorted(
            row.iteration for row in saved.values() if row.phase == "measured"
        )
        if (
            measured != list(range(len(measured)))
            or len(measured) > settings.measured_iterations
        ):
            raise ValueError(
                "Saved measured iterations are not contiguous or exceed config"
            )
        if len(measured) == settings.measured_iterations:
            logging.warning(
                "All inference measurements complete; model loading skipped"
            )
            return
        loader = ModelLoadingPipelineRunner(self.config, HuggingFaceModelLoader())
        if bundle is None:
            checkpoint, tokenizer_path = loader.paths()
            tokenizer = HuggingFaceModelLoader.load_tokenizer(tokenizer_path, loading)
        else:
            checkpoint, tokenizer = bundle.checkpoint_path, bundle.tokenizer
        texts: list[str] = []
        for raw in dataset:
            if not isinstance(raw, Mapping):
                raise TypeError("Expected a text dataset row mapping")
            text = RowUtils.read_column(raw, source.text_column)
            if not isinstance(text, str):
                raise ValueError("The configured text column must contain text")
            texts.append(text)
        corpus = TextCorpusTokenizer.encode(
            texts, tokenizer, settings.text_separator, settings.add_special_tokens
        )
        start = settings.input_token_offset
        end = start + settings.sequence_length
        tokens = corpus[start:end]
        if len(tokens) != settings.sequence_length:
            raise ValueError("Corpus is too short for the configured inference window")
        files = {
            file
            for pattern in settings.storage_patterns
            for file in checkpoint.glob(pattern)
            if file.is_file()
        }
        stored_bytes = sum(file.stat().st_size for file in files)
        if not stored_bytes:
            raise ValueError(
                "Configured storage_patterns matched no nonempty model artifacts"
            )
        if "profile" in saved and saved["profile"].model_storage_bytes != stored_bytes:
            raise ValueError("Saved model artifact size changed; use a new output")
        session = uuid4().hex
        identity = RunIdentity(
            model=self.config.run.model,
            variant=settings.variant,
            dataset=source.dataset,
            split=source.split,
            protocol_id=settings.protocol_id,
        )
        entries = self._entries(
            identity, signature, session, tokens, start, stored_bytes, saved
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = GrowingCSVWriter(path, header)
        if bundle is None:
            bundle = loader.run()
        ObservationMetadataPipelineRunner.write(
            self.config, path, settings.observer, self.observer, bundle
        )
        controller = EntryController(self.observer)
        experiment = InferenceExperiment(settings)
        for observed in controller.run_entries(
            entries, experiment, bundle, self.model_runner
        ):
            writer.write(
                ExperimentCSV.row(
                    observed.result, observed.observations, aliases, settings.observer
                )
            )
            saved[observed.result.call_id] = observed.result
            logging.info("Saved inference call: %s", observed.result.call_id)

    def _entries(
        self,
        identity: RunIdentity,
        signature: str,
        session: str,
        tokens: list[int],
        offset: int,
        stored_bytes: int,
        saved: dict[str, InferenceCallResult],
    ) -> Generator[InferenceEntry, None, None]:
        settings = self.config.experiments.inference.execution
        assert settings is not None
        phases: list[tuple[InferencePhase, int]] = (
            [("profile", 0)] if "profile" not in saved else []
        )
        phases.extend(("warmup", i) for i in range(settings.warmup_iterations))
        pending = [
            i
            for i in range(settings.measured_iterations)
            if f"measured:{i}" not in saved
        ]
        if settings.record_limit is not None:
            pending = pending[: settings.record_limit]
        phases.extend(("measured", i) for i in pending)
        for phase, iteration in phases:
            identifier = (
                "profile"
                if phase == "profile"
                else f"session:{session}:warmup:{iteration}"
                if phase == "warmup"
                else f"measured:{iteration}"
            )
            profile = saved.get("profile")
            yield InferenceEntry(
                **identity.model_dump(),
                call_id=identifier,
                entry_id=f"tokens:{offset}:{offset + len(tokens)}",
                run_signature=signature,
                session_id=session,
                phase=phase,
                iteration=iteration,
                token_ids=tokens,
                model_storage_bytes=stored_bytes,
                macs=profile.macs if profile is not None else 0,
            )


class QuantizationCostPipelineRunner:
    """Persist whole-invocation measurements supplied by a real measured backend."""

    def __init__(
        self,
        config: TopLevelConfig,
        datasets: PipelineRunner,
        model_runner: BaseModelRunner,
        observer: BaseCallObserver,
    ) -> None:
        self.config, self.datasets = config, datasets
        self.model_runner, self.observer = model_runner, observer

    def run(self, artifact_path: Path | None = None) -> None:
        source = self.config.experiments.quantization_cost
        if source is None or self.config.model_loading is None:
            raise ValueError(
                "Quantization cost execution and model_loading settings are required"
            )
        settings = source.execution
        if artifact_path is not None and settings.repetitions != 1:
            raise ValueError(
                "Automatic artifact creation requires exactly one repetition"
            )
        path = PathUtils.resolve(self.config.top_level_path, settings.output_file)
        if path.suffix.lower() != ".csv" or settings.artifact_name.is_absolute():
            raise ValueError(
                "Cost output must be CSV and artifact_name must be relative"
            )
        if path.exists() and not settings.skip_completed_calls:
            raise FileExistsError(path)
        dataset = self.datasets.load_split(source.dataset, source.split)
        fingerprint = getattr(dataset, "_fingerprint", None)
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("Saved dataset fingerprint is required for safe resume")
        signature = SignatureUtils.digest(
            {
                "model": self.config.models[self.config.run.model].model_dump(
                    mode="json"
                ),
                "loading": ModelLoadingPipelineRunner.signature(self.config),
                "quantization": self.config.quantization.model_dump(mode="json")
                if self.config.quantization is not None
                else None,
                "dataset_fingerprint": fingerprint,
                "source": source.model_dump(mode="json", exclude={"execution"}),
                "artifact_override": str(artifact_path)
                if artifact_path is not None
                else None,
                "execution": settings.model_dump(
                    mode="json",
                    exclude={
                        "record_limit",
                        "skip_completed_calls",
                        "output_file",
                        "output_columns",
                    },
                ),
            }
        )
        aliases: dict[str, str] = settings.output_columns.model_dump()
        header = ExperimentCSV.header(QuantizationCostCallResult, aliases)
        saved = ExperimentCSV.read(
            path, QuantizationCostCallResult, aliases, header, signature
        )
        indices = sorted(row.repetition for row in saved.values())
        if (
            indices != list(range(len(indices)))
            or len(indices) > settings.repetitions
            or any(
                row.call_id != f"repetition:{row.repetition}" for row in saved.values()
            )
        ):
            raise ValueError(
                "Saved quantization repetitions are invalid or noncontiguous"
            )
        pending = list(range(len(indices), settings.repetitions))
        if settings.record_limit is not None:
            pending = pending[: settings.record_limit]
        if not pending:
            logging.warning(
                "All quantization repetitions complete; model loading skipped"
            )
            return
        texts: list[str] = []
        calibration_rows = (
            dataset.shuffle(seed=settings.calibration_shuffle_seed, keep_in_memory=True)
            if settings.calibration_shuffle_seed is not None
            else dataset
        )
        for raw in calibration_rows:
            if (
                settings.calibration_record_limit is not None
                and len(texts) >= settings.calibration_record_limit
            ):
                break
            if not isinstance(raw, Mapping):
                raise TypeError("Expected calibration rows with named fields")
            text = RowUtils.read_column(raw, source.text_column)
            if not isinstance(text, str):
                raise ValueError(
                    "The configured calibration text column must contain text"
                )
            if settings.drop_blank_text and not text.strip():
                continue
            if len(text.strip()) < settings.minimum_text_characters:
                continue
            texts.append(text)
        if not texts:
            raise ValueError("No configured calibration text records")
        identity = RunIdentity(
            model=self.config.run.model,
            variant=settings.variant,
            dataset=source.dataset,
            split=source.split,
            protocol_id=settings.protocol_id,
        )
        controller = EntryController(self.observer)
        experiment = QuantizationCostExperiment()
        for repetition in pending:
            artifact = (
                artifact_path
                if artifact_path is not None
                else PathUtils.resolve(
                    self.config.top_level_path,
                    settings.artifacts_path
                    / f"repetition_{repetition}"
                    / settings.artifact_name,
                )
            )
            if artifact.exists():
                logging.warning(
                    "Artifact exists without a saved cost record; cannot remeasure past work, skipping: %s",
                    artifact,
                )
                return
            artifact.parent.mkdir(parents=True, exist_ok=True)
            entry = QuantizationCostEntry(
                **identity.model_dump(),
                call_id=f"repetition:{repetition}",
                entry_id=f"repetition:{repetition}",
                run_signature=signature,
                repetition=repetition,
                artifact_path=artifact,
                calibration_texts=texts,
            )
            # Each repetition starts from the full baseline; never requantize a mutated model.
            bundle = ModelLoadingPipelineRunner(
                self.config, HuggingFaceModelLoader()
            ).load_full()
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = GrowingCSVWriter(path, header)
            ObservationMetadataPipelineRunner.write(
                self.config, path, settings.observer, self.observer, bundle
            )
            for observed in controller.run_entries(
                [entry], experiment, bundle, self.model_runner
            ):
                if not observed.result.artifact_path.exists():
                    raise FileNotFoundError(observed.result.artifact_path)
                writer.write(
                    ExperimentCSV.row(
                        observed.result,
                        observed.observations,
                        aliases,
                        settings.observer,
                    )
                )
                logging.info(
                    "Saved quantization invocation: %s", observed.result.call_id
                )

            del bundle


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

    def _read_process_rss(
        self, config: InferenceBenchmarkConfig | QuantizationCostBenchmarkConfig
    ) -> list[ProcessRSSRecord]:
        if config.process_rss_column is None:
            return []
        roles = {
            name: getattr(config.columns, name) for name in RunIdentity.model_fields
        }
        roles.update(
            call_id=config.columns.call_id, process_rss_bytes=config.process_rss_column
        )
        return [
            ProcessRSSRecord.model_validate(row)
            for row in self._read_rows(config.input_files, roles)
        ]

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
            for row in self._read_rows(
                config.input_files, config.columns.model_dump(exclude_none=True)
            )
        ]
        rows = list(
            self.benchmark.run(
                InferenceInput(
                    config=config,
                    records=records,
                    process_rss_records=self._read_process_rss(config),
                )
            )
        )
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
            self.benchmark.run(
                QuantizationCostInput(
                    config=config,
                    records=records,
                    process_rss_records=self._read_process_rss(config),
                )
            )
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
            choices=list(get_args(PipelineModule)),
            help="Override run.modules from YAML",
        )
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        modules: list[str] = list(
            arguments.modules
            if arguments.modules is not None
            else config.run.modules or []
        )
        if not modules:
            parser.error("Select stages in run.modules or pass --modules")
        if config.run.matrix is not None:
            from src.pipelines.matrix import QuantizationMatrixPipelineRunner

            # argparse has already checked every override against PipelineModule.
            config.run.modules = cast(list[PipelineModule], modules)
            QuantizationMatrixPipelineRunner(config).run()
            return
        if "prepare_quantizer" in modules:
            from src.pipelines.quantizer_source import QuantizerSourcePipeline

            if (
                config.quantization is not None
                and config.quantization.method != "smoothquant"
            ):
                QuantizerSourcePipeline.for_config(config).prepare()
        if any(
            module in modules
            for module in (
                "model",
                "datasets",
                "dataset_subset",
                "verify",
                "experiment_accuracy",
                "experiment_perplexity",
                "experiment_inference",
                "experiment_quantization_cost",
            )
        ):
            from src.datasets.dataset_downloader import DatasetDownloader
            from src.models.model_downloader import ModelDownloader

            runner = PipelineRunner(config, ModelDownloader(), DatasetDownloader())
            runner.run(modules)
        bundle: ModelBundle | None = None
        if "experiment_quantization_cost" in modules:
            from src.factories.measured_quantizers import MeasuredQuantizerFactory

            cost = config.experiments.quantization_cost
            if cost is None or config.model_loading is None:
                raise ValueError(
                    "Quantization cost execution and model_loading settings are required"
                )
            # Measure independent full-model copies before consumers load a saved
            # quantized artifact. Keep the configured consumer path unchanged.
            cost_config = config.model_copy(deep=True)
            assert cost_config.model_loading is not None
            cost_config.model_loading.quantized_path = None
            backend = MeasuredQuantizerFactory.create(
                cost.execution.quantizer, cost_config
            )
            observer = EnvironmentObserver(
                config.model_loading.device, cost.execution.observer
            )
            QuantizationCostPipelineRunner(
                cost_config, runner, QuantizationModelRunner(backend), observer
            ).run()
        if "quantize" in modules:
            from src.factories.quantization_pipelines import QuantizationPipelineFactory

            QuantizationPipelineFactory.create(config).ensure()
        if "load" in modules:
            bundle = ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
            outcome = (
                "no inference performed"
                if config.model_loading is not None
                and config.model_loading.quantized_path is None
                else "quantized artifact ready; no experiment performed"
            )
            print(
                f"Loaded {bundle.checkpoint_path} on {bundle.device} as {bundle.dtype}; {outcome}"
            )
        if "experiment_accuracy" in modules:
            execution = config.experiments.accuracy.execution
            if execution is None or config.model_loading is None:
                raise ValueError(
                    "Accuracy execution and model_loading settings are required"
                )
            observer = EnvironmentObserver(
                config.model_loading.device, execution.observer
            )
            AccuracyPipelineRunner(
                config, runner, LikelihoodModelRunner(), observer
            ).run(bundle)
        if "experiment_perplexity" in modules:
            execution_ppl = config.experiments.perplexity.execution
            if execution_ppl is None or config.model_loading is None:
                raise ValueError(
                    "Perplexity execution and model_loading settings are required"
                )
            observer = EnvironmentObserver(
                config.model_loading.device, execution_ppl.observer
            )
            PerplexityPipelineRunner(
                config, runner, LikelihoodModelRunner(), observer
            ).run(bundle)
        if "experiment_inference" in modules:
            execution_inf = config.experiments.inference.execution
            if execution_inf is None or config.model_loading is None:
                raise ValueError(
                    "Inference execution and model_loading settings are required"
                )
            observer = EnvironmentObserver(
                config.model_loading.device, execution_inf.observer
            )
            InferencePipelineRunner(config, runner, ForwardModelRunner(), observer).run(
                bundle
            )
        if "accuracy" in modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["accuracy"]
            )
            benchmark_runner.run_accuracy()
        if "perplexity" in modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["perplexity"]
            )
            benchmark_runner.run_perplexity()
        if "inference" in modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["inference"]
            )
            benchmark_runner.run_inference()
        if "quantization_cost" in modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["quantization_cost"]
            )
            benchmark_runner.run_quantization_cost()
        if "slmq_perf" in modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["slmq_perf"]
            )
            benchmark_runner.run_slmq_perf()
        if "slmq_infer" in modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["slmq_infer"]
            )
            benchmark_runner.run_slmq_infer()
        if "slmq_quant" in modules:
            from src.factories.benchmarks import benchmark_menu

            benchmark_runner = BenchmarkPipelineRunner(
                config, benchmark_menu["slmq_quant"]
            )
            benchmark_runner.run_slmq_quant()


if __name__ == "__main__":
    PipelineCLI().run()
