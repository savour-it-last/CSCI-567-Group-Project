from __future__ import annotations

import csv
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

import yaml

from src.models.base import BaseCallObserver, ModelBundle
from src.models.config import TopLevelConfig
from src.observers.environment import ObservationSettings
from src.utils import PathUtils


class GrowingCSVWriter:
    """Append one complete row; atomically widen the file only when needed."""

    def __init__(self, path: Path, base_header: list[str]) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open("rb") as raw:
                if raw.seek(0, os.SEEK_END) == 0:
                    raise ValueError(f"Empty CSV: {path}")
                raw.seek(-1, os.SEEK_END)
                if raw.read(1) != b"\n":
                    raise ValueError(f"Incomplete CSV tail: {path}")
            with path.open(encoding="utf-8", newline="") as source:
                existing = next(csv.reader(source), None)
            if (
                existing is None
                or existing[: len(base_header)] != base_header
                or len(set(existing)) != len(existing)
            ):
                raise ValueError(f"CSV schema differs: {path}")
            self.header = existing
        else:
            self.header = base_header
            with path.open("x", encoding="utf-8", newline="") as stream:
                csv.DictWriter(stream, fieldnames=base_header).writeheader()
                stream.flush()
                os.fsync(stream.fileno())

    def write(self, row: dict[str, object]) -> None:
        known = set(self.header)
        extra = [name for name in row if name not in known]
        if not extra:
            with self.path.open("a", encoding="utf-8", newline="") as stream:
                csv.DictWriter(stream, fieldnames=self.header).writerow(row)
                stream.flush()
                os.fsync(stream.fileno())
            return
        # Same-directory replacement leaves the original valid if expansion fails.
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                expanded = self.header + extra
                writer = csv.DictWriter(stream, fieldnames=expanded)
                writer.writeheader()
                with self.path.open(encoding="utf-8", newline="") as source:
                    for previous in csv.DictReader(source, strict=True):
                        if None in previous or any(
                            value is None for value in previous.values()
                        ):
                            raise ValueError(
                                "Malformed existing CSV row; refusing to rewrite it"
                            )
                        writer.writerow(previous)
                writer.writerow(row)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, stat.S_IMODE(self.path.stat().st_mode))
            os.replace(temporary, self.path)
            self.header = expanded
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


class ObservationMetadataPipelineRunner:
    """Record one flat environment row, outside the model-call timing scope."""

    @staticmethod
    def source_values(settings: ObservationSettings) -> dict[str, str | None]:
        declared = settings.metadata.source_commit or os.environ.get(
            "PROJECT_SOURCE_COMMIT"
        )
        if declared == "unknown":
            declared = None
        values: dict[str, str | None] = {
            "source.declared_commit": declared,
            "source.git_commit": None,
            "source.git_dirty": None,
        }
        git = shutil.which("git")
        if git is not None:
            root = str(Path(__file__).resolve().parents[2])
            revision = subprocess.run(
                [git, "-C", root, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if revision.returncode == 0:
                values["source.git_commit"] = revision.stdout.strip()
                status = subprocess.run(
                    [git, "-C", root, "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if status.returncode == 0:
                    values["source.git_dirty"] = str(bool(status.stdout.strip()))
        return values

    @classmethod
    def write(
        cls,
        config: TopLevelConfig,
        result_path: Path,
        settings: ObservationSettings,
        observer: BaseCallObserver,
        model: ModelBundle,
    ) -> None:
        selected = settings.files.environment_file
        destination = (
            PathUtils.resolve(config.top_level_path, selected)
            if selected is not None
            else result_path.with_name(f"{result_path.stem}_environment.csv")
        )
        if destination.resolve() == result_path.resolve():
            raise ValueError("Environment and result CSVs require distinct paths")
        values = observer.metadata_values()
        values["result_file"] = str(result_path)
        if settings.metadata.source:
            values.update(cls.source_values(settings))
        if settings.metadata.resolved_config:
            # Full YAML is a quoted scalar CSV field, preserving the exact config
            # without adding a new format for experimental result records.
            values["config.resolved_yaml"] = yaml.safe_dump(
                config.model_dump(mode="json"), sort_keys=False
            )
        if settings.metadata.model:
            first = next(model.model.parameters(), None)
            values.update(
                {
                    "model.actual_device": str(first.device)
                    if first is not None
                    else None,
                    "model.actual_dtype": str(first.dtype)
                    if first is not None
                    else None,
                    "model.checkpoint_path": str(model.checkpoint_path),
                    "model.tokenizer_path": str(model.tokenizer_path),
                }
            )
        observer.environment_id = uuid4().hex
        row: dict[str, object] = {"environment_id": observer.environment_id, **values}
        row["unavailable_metadata"] = "; ".join(
            key for key, value in values.items() if value is None
        )
        GrowingCSVWriter(
            destination, ["environment_id", "created_at", "process_id", "device"]
        ).write(row)
