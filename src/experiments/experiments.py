from pydantic import BaseModel

from src.experiments.inference import InferenceConfig
from src.experiments.multiple_choice import AccuracyConfig
from src.experiments.perplexity import PerplexityConfig
from src.experiments.quantization_cost import QuantizationCostConfig


class ExperimentsConfig(BaseModel):
    accuracy: AccuracyConfig
    perplexity: PerplexityConfig
    inference: InferenceConfig
    quantization_cost: QuantizationCostConfig | None = None
