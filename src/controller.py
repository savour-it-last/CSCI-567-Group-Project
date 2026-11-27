"""
Controller that CURRENTLY only uses dummies.

Usually we dont need a base class for a controller but we dunno or have not fixed
how we are gonna read and write stuff so we can switch to another controller if need be later on.
"""

import logging
from collections.abc import Iterable
from typing import Any, Generator
from uuid import uuid4

from base import (
    BaseBenchmark,
    BaseExperiment,
    BaseModelRunner,
    BaseObserver,
    BaseQuantizer,
    ModelOutput,
)
from src.models.base import (
    BaseCallObserver,
    BaseEntryExperiment,
    EntryT,
    ModelBundle,
    ObservedEntryResult,
    ResultT,
)


# NOTE: At the end there is a string in every class method, that is to pick which experiment or benchmarks, etc to run from the menu
class Controller:
    def __init__(
        self,
        model_runners: dict[str, BaseModelRunner],
        experiments: dict[str, BaseExperiment],
        benchmarks: dict[str, BaseBenchmark],
        observer: BaseObserver,
        quantizers: dict[str, BaseQuantizer] | None = None,
    ) -> None:
        self.model_runners = model_runners
        self.experiments = experiments
        self.benchmarks = benchmarks
        self.observer = observer
        self.quantizers = quantizers

    def quantize_model(
        self,
        input_path: str,
        output_path: str,
        quantization_config: Any,
        quantizer: str,
    ) -> None:
        """Quantize a model using the selected quantizer."""
        if not self.quantizers:
            logging.warning("No quantizer passed")
            return

        selected_quantizer = self.quantizers[quantizer]

        # TODO: Check model existence and whether output already exists.
        # TODO: Replace the path placeholder with a loaded model.
        model = input_path

        quantized_path = selected_quantizer.quantize(
            model=model,
            config=quantization_config,
        )

        logging.info("Quantizer returned: %s", quantized_path)

        # TODO: The quantizer interface needs a destination argument
        # before output_path can control where the model is saved.
        logging.info("Requested output path: %s", output_path)

    def run_experiment(
        self,
        model_path: str,
        input_path: str,
        output_path: str,
        experiment: str,
        model_runner: str = "dummy",
    ) -> Generator[dict[str, Any], None, None]:
        """
        Yield each experiment result with its run ID and resource measurements.

        Each yielded record contains:
            - The fields returned by the experiment, such as "output".
            - "run_id": a unique string identifying this individual run.
            - "environment_metrics": a dictionary mapping each observation
            timestamp to an EnvironmentMetrics instance.

        NOTE:
            Currently, all measurements for one run are grouped inside one
            result record. Five observer readings therefore produce one record
            containing five measurements, all associated with the same run ID.

            The number of measurements depends on what the observer collected.
            We can change this representation later, for example by saving
            measurements as separate rows linked through run_id.

        Example of ONE yielded record with FIVE observer readings:
            {
                "output": "dummy_output_0",
                "run_id": "a620d71c-0288-4372-a263-0c572232597b",
                "environment_metrics": {
                    datetime(2026, 10, 29, 12, 0, 0): EnvironmentMetrics(
                        cpu_usage=10.0,
                        memory_usage=1000.0,
                        gpu_usage=20.0,
                    ),
                    datetime(2026, 10, 29, 12, 0, 1): EnvironmentMetrics(
                        cpu_usage=15.0,
                        memory_usage=1050.0,
                        gpu_usage=30.0,
                    ),
                    datetime(2026, 10, 29, 12, 0, 2): EnvironmentMetrics(
                        cpu_usage=25.0,
                        memory_usage=1100.0,
                        gpu_usage=50.0,
                    ),
                    datetime(2026, 10, 29, 12, 0, 3): EnvironmentMetrics(
                        cpu_usage=20.0,
                        memory_usage=1080.0,
                        gpu_usage=40.0,
                    ),
                    datetime(2026, 10, 29, 12, 0, 4): EnvironmentMetrics(
                        cpu_usage=12.0,
                        memory_usage=1020.0,
                        gpu_usage=25.0,
                    ),
                },
            }
        """
        selected_experiment = self.experiments[experiment]
        selected_runner = self.model_runners[model_runner]

        # TODO: Check paths and replace these placeholders with loaded objects.
        model = model_path
        input_data = input_path

        results = selected_experiment.run(
            model=model,
            model_runner=selected_runner,
            input_data=input_data,
        )

        try:
            while True:
                run_id = str(uuid4())

                # Generator execution happens inside next(), so observation
                # must begin before requesting the next result.
                self.observer.start()
                try:
                    result = next(results)
                except StopIteration:
                    return
                finally:
                    metrics = self.observer.stop()

                record = {
                    **result,
                    "run_id": run_id,
                    "environment_metrics": metrics,
                }

                # TODO: Save this record using the chosen output format.
                logging.info(
                    "Experiment run %s completed; output destination: %s",
                    run_id,
                    output_path,
                )

                yield record
        finally:
            results.close()

    def run_benchmark(
        self,
        model_output: ModelOutput,
        benchmark: str,
    ) -> Generator[dict[str, Any], None, None]:
        """Yield calculations from the selected benchmark."""
        selected_benchmark = self.benchmarks[benchmark]
        yield from selected_benchmark.run(input_data=model_output)


class EntryController:
    """New experiments return one result; this controller generates over entries."""

    def __init__(self, observer: BaseCallObserver) -> None:
        self.observer = observer

    def run_entries(
        self,
        entries: Iterable[EntryT],
        experiment: BaseEntryExperiment[EntryT, ResultT],
        model: ModelBundle,
        model_runner: BaseModelRunner,
    ) -> Generator[ObservedEntryResult[ResultT], None, None]:
        for entry in entries:
            self.observer.start()
            try:
                result = experiment.execute(model, model_runner, entry)
            finally:
                # Cleanup is mandatory on failures; exceptions are never swallowed.
                measurements = self.observer.stop()
            yield ObservedEntryResult(result, measurements)
