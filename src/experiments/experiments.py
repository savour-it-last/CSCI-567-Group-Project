from pydantic import BaseModel

from src.experiments.multiple_choice import AccuracyConfig
from src.experiments.perplexity import PerplexityConfig
from src.experiments.text import TextInputConfig


class ExperimentsConfig(BaseModel):
    accuracy: AccuracyConfig
    perplexity: PerplexityConfig
    inference: TextInputConfig
