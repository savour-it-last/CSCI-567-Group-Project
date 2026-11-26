from pydantic import BaseModel

from src.experiments.multiple_choice import AccuracyConfig
from src.experiments.text import TextInputConfig


class ExperimentsConfig(BaseModel):
    accuracy: AccuracyConfig
    perplexity: TextInputConfig
    inference: TextInputConfig
