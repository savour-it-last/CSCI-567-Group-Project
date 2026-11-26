from base import TokenUsage
from src.controller import Controller
from src.factories.benchmarks import benchmark_menu
from src.factories.experiments import experiments_menu
from src.factories.model_runners import model_runner_menu
from src.factories.observers import observer_menu
from src.factories.quantizers import quantizer_menu


class DummyPipelineRunner:
    """Preserve the original dummy demonstration independently of acquisition."""

    def run(self) -> None:
        controller = Controller(
            model_runners={"dummy": model_runner_menu["dummy"]},
            experiments={"dummy": experiments_menu["dummy"]},
            benchmarks={"dummy": benchmark_menu["dummy"]},
            observer=observer_menu["dummy"],
            quantizers={"dummy": quantizer_menu["dummy"]},
        )

        controller.quantize_model(
            input_path="dummy_model",
            output_path="dummy_quantized_model",
            quantization_config={},
            quantizer="dummy",
        )

        for result in controller.run_experiment(
            model_path="dummy_model",
            input_path="dummy_input",
            output_path="dummy_results",
            experiment="dummy",
            model_runner="dummy",
        ):
            print(result)

        # DummyExperiment does not call the runner yet, so exercise it directly.
        model_output = controller.model_runners["dummy"].run(
            model="dummy_model",
            input_data="dummy_input",
            token_usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

        for result in controller.run_benchmark(
            model_output=model_output,
            benchmark="dummy",
        ):
            print(result)
