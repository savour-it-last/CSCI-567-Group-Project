from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import cast

import yaml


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
