from typing import Any

from base import BaseModelRunner, ModelOutput, TokenUsage
from src.models.base import BaseMeasuredQuantizer, ModelBundle
from src.models.quantization import QuantizationMeasurement, QuantizationRequest


class QuantizationOutput(ModelOutput):
    measurement: QuantizationMeasurement


class QuantizationModelRunner(BaseModelRunner):
    """Dispatch once; the backend must measure its actual quantizing process."""

    def __init__(self, quantizer: BaseMeasuredQuantizer) -> None:
        self.quantizer = quantizer

    def run(
        self, model: Any, input_data: Any, token_usage: TokenUsage
    ) -> QuantizationOutput:
        if not isinstance(model, ModelBundle) or not isinstance(
            input_data, QuantizationRequest
        ):
            raise TypeError(
                "Quantization runner requires ModelBundle and QuantizationRequest"
            )
        measurement = self.quantizer.quantize(model, input_data)
        return QuantizationOutput(
            output=str(measurement.artifact_path),
            token_usage=token_usage,
            measurement=measurement,
        )
