from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)

from src.pipelines.quantizer_source import QuantizerSourceSettings


class OmniQuantSettings(BaseModel):
    source: QuantizerSourceSettings
    weight_bits: Literal[4, 8]
    activation_bits: Literal[8]
    weight_symmetric: Literal[False]
    activation_symmetric: Literal[True]
    epochs: PositiveInt
    batch_size: PositiveInt
    seed: NonNegativeInt
    lwc: Literal[True]
    let: Literal[True]
    augmented_loss: bool
    deactivate_amp: bool
    probability_bits: Literal[16]
    weight_group_size: int | None
    weight_quantization: Literal["per_channel"]
    activation_quantization: Literal["per_token"]
    alpha: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    let_lr: PositiveFloat
    lwc_lr: PositiveFloat
    weight_decay: NonNegativeFloat
    text_separator: str
    calibration_max_length: PositiveInt
    add_special_tokens: bool
    lwc_initial_value: Literal[4]
