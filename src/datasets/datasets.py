from pathlib import Path

from pydantic import BaseModel


class DatasetConfig(BaseModel):
    source: str
    subset: str | None
    revision: str | None
    folder: Path
    data_files: dict[str, str] | None
    trust_remote_code: bool
