from collections.abc import Mapping
from typing import cast


def read_column(row: Mapping[str, object], column: str) -> object:
    """Support column names and nested fields such as choices.text."""
    value: object = row
    for key in column.split("."):
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"Missing configured column: {column}")
        value = cast(Mapping[str, object], value)[key]
    return value
