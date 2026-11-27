from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt


class QuantizationRequest(BaseModel):
    repetition: NonNegativeInt
    artifact_path: Path
    calibration_texts: list[str]


class QuantizationMeasurement(BaseModel):
    """Backend-owned measurements from the process that actually quantized."""

    artifact_path: Path
    elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    peak_gpu_memory_bytes: NonNegativeInt | None
    measurement_scope: Literal["in_process", "subprocess"]
    measurement_process_id: PositiveInt
    measurement_device: Annotated[str, Field(min_length=1)]
    measurement_torch_version: Annotated[str, Field(min_length=1)]
