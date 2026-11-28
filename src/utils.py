from collections.abc import Iterable, Mapping
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import yaml

from src.models.benchmark import ProcessRSSRecord, RunKey


class PathUtils:
    @staticmethod
    def resolve(root: Path, path: Path) -> Path:
        """Resolve a relative path against its explicit root; retain absolute paths."""
        return (root / path).resolve()


class RowUtils:
    @staticmethod
    def first(rows: Iterable[object]) -> Mapping[str, object]:
        """Get the first row and verify that it contains named fields."""
        row = next(iter(rows), None)
        if not isinstance(row, Mapping):
            raise ValueError("Expected a nonempty dataset containing row mappings")
        return cast(Mapping[str, object], row)

    @staticmethod
    def read_column(row: Mapping[str, object], column: str) -> object:
        """Resolve a column name or nested field such as choices.text."""
        value: object = row
        for key in column.split("."):
            if not isinstance(value, Mapping) or key not in value:
                raise ValueError(f"Missing configured column: {column}")
            value = cast(Mapping[str, object], value)[key]
        return value


class ColumnUtils:
    @staticmethod
    def validate_headers(headers: Iterable[str] | None, columns: Iterable[str]) -> None:
        if headers is None:
            raise ValueError("CSV header is required")
        names = list(headers)
        if len(names) != len(set(names)):
            raise ValueError("Duplicate CSV headers")
        missing = set(columns) - set(names)
        if missing:
            raise ValueError(f"Missing configured CSV columns: {sorted(missing)}")

    @staticmethod
    def map_row(
        row: Mapping[str, object], columns: Mapping[str, str]
    ) -> dict[str, object]:
        return {role: row[column] for role, column in columns.items()}


class SignatureUtils:
    @staticmethod
    def digest(settings: Mapping[str, object]) -> str:
        return sha256(
            yaml.safe_dump(dict(settings), sort_keys=True).encode()
        ).hexdigest()


class ActivationScaleCollector:
    """One bound hook per linear layer; no file I/O or retained computation graph."""

    def __init__(self, name: str, scales: dict[str, Any]) -> None:
        self.name, self.scales = name, scales

    def __call__(self, module: object, inputs: tuple[Any, ...], output: object) -> None:
        torch = import_module("torch")
        values = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        current = values.abs().amax(dim=0).float().cpu()
        previous = self.scales.get(self.name)
        self.scales[self.name] = (
            current if previous is None else torch.maximum(previous, current)
        )


class MemoryUtils:
    @staticmethod
    def index_rss(
        records: list[ProcessRSSRecord], expected: set[tuple[RunKey, str]]
    ) -> dict[tuple[RunKey, str], int]:
        values: dict[tuple[RunKey, str], int] = {}
        for row in records:
            key = (row.key(), row.call_id)
            if key in values or key not in expected:
                raise ValueError("Duplicate or unmatched process RSS call")
            values[key] = row.process_rss_bytes
        if values and set(values) != expected:
            raise ValueError("Process RSS must cover every input call")
        return values

    @staticmethod
    def maximum_observed(values: list[int | None]) -> int | None:
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError("Process RSS must be present for every summarized call")
        return max(value for value in values if value is not None)
