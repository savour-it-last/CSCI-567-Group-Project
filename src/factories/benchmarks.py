from base import BaseBenchmark
from src.benchmarks.accuracy import AccuracyBenchmark
from src.benchmarks.inference import InferenceBenchmark
from src.benchmarks.perplexity import PerplexityBenchmark
from src.benchmarks.quantization_cost import QuantizationCostBenchmark
from src.benchmarks.slmq_infer import InferenceScoreBenchmark
from src.benchmarks.slmq_perf import PerformanceBenchmark
from src.benchmarks.slmq_quant import QuantizationScoreBenchmark

benchmark_menu: dict[str, BaseBenchmark] = {
    "accuracy": AccuracyBenchmark(),
    "perplexity": PerplexityBenchmark(),
    "inference": InferenceBenchmark(),
    "quantization_cost": QuantizationCostBenchmark(),
    "slmq_perf": PerformanceBenchmark(),
    "slmq_infer": InferenceScoreBenchmark(),
    "slmq_quant": QuantizationScoreBenchmark(),
}
