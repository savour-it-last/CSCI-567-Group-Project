from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from src.datasets.datasets import DatasetConfig
from src.datasets.subset import DatasetSubsetSelector, SubsetSelection
from src.experiments.multiple_choice import (
    AccuracyInputConfig,
    AccuracyQuestionIdentity,
)
from src.utils import PathUtils, RowUtils

if TYPE_CHECKING:
    from datasets import Dataset

    from src.models.config import TopLevelConfig


class SubsetTraceColumns(BaseModel):
    source_index: str
    entry_id: str


class DatasetSubsetConfig(BaseModel):
    output_path: Path
    seed: int
    columns: SubsetTraceColumns
    datasets: dict[str, SubsetSelection]


class SubsetRow(BaseModel):
    source_index: int
    entry_id: str
    sha256: str


class SubsetManifest(BaseModel):
    source: DatasetConfig
    source_fingerprint: str
    source_rows: int
    seed: int
    random_generator: Literal["random.Random.sample"]
    python_version: str
    sampling_method: Literal["uniform", "proportional_stratified"]
    trace_columns: SubsetTraceColumns
    source_input: AccuracyInputConfig
    selection: SubsetSelection
    rows: list[SubsetRow]


class DatasetSubsetPipelineRunner:
    """Publish reusable dataset splits and the exact source-row selection once."""

    def __init__(self, config: TopLevelConfig) -> None:
        self.config = config

    @staticmethod
    def row_digest(row: dict[str, Any]) -> str:
        encoded = json.dumps(
            row, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def run(self) -> None:
        from datasets import Dataset, DatasetDict, load_from_disk

        settings = self.config.dataset_subsets
        if settings is None or not settings.datasets:
            raise ValueError("dataset_subsets must select at least one dataset")
        trace_names = list(settings.columns.model_dump().values())
        if any(not name.strip() for name in trace_names) or len(
            set(trace_names)
        ) != len(trace_names):
            raise ValueError("Subset trace columns must be distinct nonempty names")
        output = PathUtils.resolve(self.config.top_level_path, settings.output_path)
        for name, selection in settings.datasets.items():
            source_config = self.config.datasets[name]
            source_input = self.config.experiments.accuracy.datasets[name]
            if source_input.split != selection.split:
                raise ValueError(
                    "Subset split must match the configured accuracy split"
                )
            source_path = PathUtils.resolve(
                self.config.top_level_path,
                self.config.paths.datasets / source_config.folder,
            )
            destination = (output / name).resolve()
            if not destination.is_relative_to(output) or destination == output:
                raise ValueError("Subset destination must stay inside output_path")
            if destination.is_relative_to(source_path) or source_path.is_relative_to(
                destination
            ):
                raise ValueError("Subset output must be separate from source datasets")
            loaded = load_from_disk(str(source_path))
            if not isinstance(loaded, DatasetDict):
                raise TypeError(f"Expected named dataset splits: {name}")
            source = loaded[selection.split]
            if not isinstance(source, Dataset):
                raise TypeError(f"Expected a dataset: {name}/{selection.split}")
            if set(trace_names).intersection(source.column_names):
                raise ValueError(
                    "Subset trace columns must not overwrite source columns"
                )
            if destination.exists():
                manifest = SubsetManifest.model_validate_json(
                    (destination / "selection.json").read_text(encoding="utf-8")
                )
                if (
                    manifest.source != source_config
                    or manifest.source_fingerprint != source._fingerprint
                    or manifest.source_rows != len(source)
                    or manifest.seed != settings.seed
                    or manifest.selection != selection
                    or manifest.trace_columns != settings.columns
                    or manifest.source_input != source_input
                ):
                    raise ValueError(
                        f"Existing subset differs; choose a new output_path: {destination}"
                    )
                self.verify(destination, source, manifest)
                logging.warning(
                    "Dataset subset already exists; skipping: %s", destination
                )
                continue
            strata = None
            if selection.stratify_column is not None:
                strata = []
                for row in source:
                    value = RowUtils.read_column(row, selection.stratify_column)
                    if not isinstance(value, str) or not value:
                        raise ValueError(
                            "Stratification values must be nonempty strings"
                        )
                    strata.append(value)
            indices = DatasetSubsetSelector.select(
                len(source), selection.size, settings.seed, strata
            )
            entry_ids = self.source_entry_ids(source, source_input, indices)
            manifest = SubsetManifest(
                source=source_config,
                source_fingerprint=source._fingerprint,
                source_rows=len(source),
                seed=settings.seed,
                random_generator="random.Random.sample",
                python_version=platform.python_version(),
                sampling_method="uniform"
                if strata is None
                else "proportional_stratified",
                trace_columns=settings.columns,
                source_input=source_input,
                selection=selection,
                rows=[
                    SubsetRow(
                        source_index=index,
                        entry_id=entry_ids[index],
                        sha256=self.row_digest(source[index]),
                    )
                    for index in indices
                ],
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Publish only a complete artifact. A failed write cleans its staging
            # folder, never overwrites the source, and never marks a partial subset done.
            with TemporaryDirectory(dir=destination.parent, prefix=".subset-") as temp:
                staging = Path(temp) / "dataset"
                subset = (
                    source.select(indices)
                    # Avoid Datasets writing flattening caches beside read-only
                    # source Arrow files when provenance columns are added.
                    .flatten_indices(keep_in_memory=True)
                    .add_column(settings.columns.source_index, indices)
                    .add_column(
                        settings.columns.entry_id,
                        [entry_ids[index] for index in indices],
                    )
                )
                DatasetDict({selection.split: subset}).save_to_disk(str(staging))
                (staging / "selection.json").write_text(
                    manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                self.verify(staging, source, manifest)
                os.replace(staging, destination)
            logging.info("Saved %s questions to %s", selection.size, destination)

    @classmethod
    def source_entry_ids(
        cls, source: Dataset, settings: AccuracyInputConfig, indices: list[int]
    ) -> dict[int, str]:
        selected = set(indices)
        seen: set[str] = set()
        identities: dict[int, str] = {}
        # Scan the full split, including unselected rows, so a repeated source
        # ID gets the same suffix it received in the full experiment.
        for index, row in enumerate(source):
            entry_id = AccuracyQuestionIdentity.unique(
                AccuracyQuestionIdentity.read(row, index, settings.columns.entry_id),
                index,
                seen,
                settings.preprocessing,
            )
            if index in selected:
                identities[index] = entry_id
        return identities

    @classmethod
    def verify(cls, path: Path, source: Dataset, manifest: SubsetManifest) -> None:
        from datasets import DatasetDict, load_from_disk

        saved = load_from_disk(str(path))
        if not isinstance(saved, DatasetDict):
            raise TypeError("Expected a saved subset with named splits")
        if set(saved) != {manifest.selection.split}:
            raise ValueError("Saved subset splits do not match the selection")
        subset = saved[manifest.selection.split]
        columns = manifest.trace_columns
        trace_names = {columns.source_index, columns.entry_id}
        if set(subset.column_names) != set(source.column_names) | trace_names:
            raise ValueError(
                "Saved subset columns do not match source and trace columns"
            )
        indices = [row.source_index for row in manifest.rows]
        if (
            len(subset) != manifest.selection.size
            or len(indices) != len(subset)
            or indices != sorted(set(indices))
            or any(index < 0 or index >= len(source) for index in indices)
        ):
            raise ValueError("Saved subset row positions or size do not match")
        entry_ids = cls.source_entry_ids(source, manifest.source_input, indices)
        for ordinal, row in enumerate(manifest.rows):
            saved_row = subset[ordinal]
            original = {
                key: value for key, value in saved_row.items() if key not in trace_names
            }
            if (
                cls.row_digest(source[row.source_index]) != row.sha256
                or cls.row_digest(original) != row.sha256
                or saved_row[columns.source_index] != row.source_index
                or saved_row[columns.entry_id] != row.entry_id
                or entry_ids[row.source_index] != row.entry_id
            ):
                raise ValueError("Saved subset does not match its original source rows")
