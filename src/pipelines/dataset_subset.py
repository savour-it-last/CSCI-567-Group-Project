from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from src.datasets.datasets import DatasetConfig
from src.datasets.subset import DatasetSubsetSelector, SubsetSelection
from src.utils import PathUtils, RowUtils

if TYPE_CHECKING:
    from datasets import Dataset

    from src.models.config import TopLevelConfig


class DatasetSubsetConfig(BaseModel):
    output_path: Path
    seed: int
    datasets: dict[str, SubsetSelection]


class SubsetRow(BaseModel):
    source_index: int
    sha256: str


class SubsetManifest(BaseModel):
    source: DatasetConfig
    source_fingerprint: str
    source_rows: int
    seed: int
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
        output = PathUtils.resolve(self.config.top_level_path, settings.output_path)
        for name, selection in settings.datasets.items():
            source_config = self.config.datasets[name]
            source_path = PathUtils.resolve(
                self.config.top_level_path,
                self.config.paths.datasets / source_config.folder,
            )
            destination = (output / name / selection.split).resolve()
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
            manifest = SubsetManifest(
                source=source_config,
                source_fingerprint=source._fingerprint,
                source_rows=len(source),
                seed=settings.seed,
                selection=selection,
                rows=[
                    SubsetRow(source_index=index, sha256=self.row_digest(source[index]))
                    for index in indices
                ],
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Publish only a complete artifact. A failed write cleans its staging
            # folder, never overwrites the source, and never marks a partial subset done.
            with TemporaryDirectory(dir=destination.parent, prefix=".subset-") as temp:
                staging = Path(temp) / "dataset"
                DatasetDict({selection.split: source.select(indices)}).save_to_disk(
                    str(staging)
                )
                (staging / "selection.json").write_text(
                    manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                self.verify(staging, source, manifest)
                os.replace(staging, destination)
            logging.info("Saved %s questions to %s", selection.size, destination)

    @classmethod
    def verify(cls, path: Path, source: Dataset, manifest: SubsetManifest) -> None:
        from datasets import DatasetDict, load_from_disk

        saved = load_from_disk(str(path))
        if not isinstance(saved, DatasetDict):
            raise TypeError("Expected a saved subset with named splits")
        if set(saved) != {manifest.selection.split}:
            raise ValueError("Saved subset splits do not match the selection")
        subset = saved[manifest.selection.split]
        indices = [row.source_index for row in manifest.rows]
        if (
            len(subset) != manifest.selection.size
            or len(indices) != len(subset)
            or indices != sorted(set(indices))
            or any(index < 0 or index >= len(source) for index in indices)
        ):
            raise ValueError("Saved subset row positions or size do not match")
        for ordinal, row in enumerate(manifest.rows):
            if (
                cls.row_digest(source[row.source_index]) != row.sha256
                or cls.row_digest(subset[ordinal]) != row.sha256
            ):
                raise ValueError("Saved subset does not match its original source rows")
