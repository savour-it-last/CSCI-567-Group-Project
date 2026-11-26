from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast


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
