from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from src.benchmarks.accuracy import AccuracyBenchmarkConfig
from src.benchmarks.inference import InferenceBenchmarkConfig
from src.benchmarks.perplexity import PerplexityBenchmarkConfig
from src.benchmarks.quantization_cost import QuantizationCostBenchmarkConfig
from src.benchmarks.slmq_infer import InferenceScoreConfig
from src.benchmarks.slmq_perf import PerformanceBenchmarkConfig
from src.benchmarks.slmq_quant import QuantizationScoreConfig
from src.datasets.datasets import DatasetConfig
from src.experiments.experiments import ExperimentsConfig
from src.models.model_loader import ModelLoadingConfig
from src.pipelines.dataset_subset import DatasetSubsetConfig
from src.quantizers.omniquant_cpu import OmniQuantCPUConfig
from src.quantizers.omniquant_cuda import OmniQuantCUDAConfig
from src.quantizers.smoothquant import SmoothQuantConfig
from src.quantizers.spinquant_cpu import SpinQuantCPUConfig
from src.quantizers.spinquant_cuda import SpinQuantCUDAConfig

QuantizationRecipe = (
    SmoothQuantConfig
    | SpinQuantCPUConfig
    | OmniQuantCPUConfig
    | OmniQuantCUDAConfig
    | SpinQuantCUDAConfig
)


class QuantizationCase(BaseModel):
    variant: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]
    quantization: QuantizationRecipe | None


class MatrixSettings(BaseModel):
    output_path: Path
    cases: Annotated[list[QuantizationCase], Field(min_length=1)]


class PathsConfig(BaseModel):
    datasets: Path
    full_models: Path


class ModelConfig(BaseModel):
    source: str
    revision: str
    folder: Path
    allow_patterns: list[str]


PipelineModule = Literal[
    "model",
    "prepare_quantizer",
    "load",
    "quantize",
    "datasets",
    "dataset_subset",
    "verify",
    "experiment_accuracy",
    "experiment_perplexity",
    "experiment_inference",
    "experiment_quantization_cost",
    "accuracy",
    "perplexity",
    "inference",
    "quantization_cost",
    "slmq_perf",
    "slmq_infer",
    "slmq_quant",
]


class RunConfig(BaseModel):
    model: str
    matrix: MatrixSettings | None = None
    modules: list[PipelineModule] | None = None
    datasets: list[str] | None = None


class BenchmarkConfig(BaseModel):
    input_path: Path
    output_path: Path
    skip_existing_outputs: bool
    accuracy: AccuracyBenchmarkConfig | None
    perplexity: PerplexityBenchmarkConfig | None
    inference: InferenceBenchmarkConfig | None
    quantization_cost: QuantizationCostBenchmarkConfig | None
    slmq_perf: PerformanceBenchmarkConfig | None
    slmq_infer: InferenceScoreConfig | None
    slmq_quant: QuantizationScoreConfig | None


class TopLevelConfig(BaseModel):
    dataset_subsets: DatasetSubsetConfig | None = None
    quantization: QuantizationRecipe | None = None
    top_level_path: Path
    paths: PathsConfig
    run: RunConfig
    models: dict[str, ModelConfig]
    datasets: dict[str, DatasetConfig]
    experiments: ExperimentsConfig
    benchmarks: BenchmarkConfig | None
    model_loading: ModelLoadingConfig | None
