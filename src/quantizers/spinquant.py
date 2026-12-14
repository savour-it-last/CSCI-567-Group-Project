from typing import Literal

from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt

from src.pipelines.quantizer_source import QuantizerSourceSettings


class SpinQuantSettings(BaseModel):
    source: QuantizerSourceSettings
    weight_bits: Literal[4, 8]
    activation_bits: Literal[8]
    weight_symmetric: Literal[False]
    activation_symmetric: Literal[False]
    key_bits: Literal[16]
    value_bits: Literal[16]
    optimization_steps: PositiveInt
    learning_rate: PositiveFloat
    train_batch_size: PositiveInt
    seed: NonNegativeInt
    calibration_max_length: PositiveInt
    add_special_tokens: bool
    text_separator: str
    round_to_nearest: Literal[True]
    weight_clipping: bool
    # Validated direct upstream arguments; method-owned fields cannot be overridden.
    ptq_overrides: dict[str, str | int | float | bool]
