from typing import Annotated, NamedTuple

from pydantic import BaseModel, Field, PositiveInt


class RunKey(NamedTuple):
    model: str
    variant: str
    dataset: str
    split: str
    protocol_id: str


class RunIdentity(BaseModel):
    # Nonempty identifiers are record-format constraints, not experiment settings.
    model: Annotated[str, Field(min_length=1)]
    variant: Annotated[str, Field(min_length=1)]
    dataset: Annotated[str, Field(min_length=1)]
    split: Annotated[str, Field(min_length=1)]
    protocol_id: Annotated[str, Field(min_length=1)]

    def key(self) -> RunKey:
        return RunKey(
            self.model, self.variant, self.dataset, self.split, self.protocol_id
        )


class ProcessRSSRecord(RunIdentity):
    call_id: Annotated[str, Field(min_length=1)]
    process_rss_bytes: PositiveInt
