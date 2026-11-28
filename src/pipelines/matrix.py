from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import yaml

from src.datasets.dataset_downloader import DatasetDownloader
from src.models.config import PipelineModule, QuantizationCase, TopLevelConfig
from src.models.model_downloader import ModelDownloader
from src.pipelines.observation import GrowingCSVWriter
from src.pipelines.quantizer_source import QuantizerSourcePipeline
from src.utils import PathUtils


class QuantizationMatrixPipelineRunner:
    """Serial independent production runs, sharing only the acquired inputs on disk."""

    ACQUISITION = {"model", "datasets", "verify", "prepare_quantizer"}
    QUANTIZATION = {"quantize", "experiment_quantization_cost", "quantization_cost"}

    def __init__(self, config: TopLevelConfig) -> None:
        if config.run.matrix is None or config.model_loading is None:
            raise ValueError("Matrix settings and model_loading are required")
        self.config, self.settings = config, config.run.matrix
        variants = [case.variant for case in self.settings.cases]
        if len(set(variants)) != len(variants):
            raise ValueError("Matrix variants must be unique")

    def case_config(self, case: QuantizationCase) -> TopLevelConfig:
        selected = self.config.model_copy(deep=True)
        selected.run.matrix = None
        selected.quantization = (
            case.quantization.model_copy(deep=True)
            if case.quantization is not None
            else None
        )
        prefix = self.settings.output_path / case.variant
        assert selected.model_loading is not None
        if selected.benchmarks is None:
            raise ValueError("Configure saved-data benchmarks for matrix runs")
        if (
            selected.benchmarks.input_path.is_absolute()
            or selected.benchmarks.output_path.is_absolute()
        ):
            raise ValueError("Matrix benchmark input/output paths must be relative")
        for calculator in (
            selected.benchmarks.accuracy,
            selected.benchmarks.perplexity,
            selected.benchmarks.inference,
            selected.benchmarks.quantization_cost,
        ):
            if calculator is not None and calculator.output_file.is_absolute():
                raise ValueError("Matrix benchmark output files must be relative")
        for source in (
            selected.experiments.accuracy,
            selected.experiments.perplexity,
            selected.experiments.inference,
        ):
            execution = source.execution
            if execution is None:
                raise ValueError("Configure all three experiment types for the matrix")
            if execution.output_file.is_absolute():
                raise ValueError("Matrix experiment output files must be relative")
            execution.output_file = prefix / execution.output_file
            execution.variant = case.variant
        cost = selected.experiments.quantization_cost
        if cost is None:
            raise ValueError("Configure the quantization-cost stage")
        if (
            cost.execution.output_file.is_absolute()
            or cost.execution.artifacts_path.is_absolute()
        ):
            raise ValueError("Matrix cost output and artifact paths must be relative")
        cost.execution.output_file = prefix / cost.execution.output_file
        cost.execution.artifacts_path = prefix / cost.execution.artifacts_path
        cost.execution.variant = case.variant
        selected.model_loading.quantized_path = (
            cost.execution.artifacts_path
            / "repetition_0"
            / cost.execution.artifact_name
            if case.quantization is not None
            else None
        )
        if case.quantization is not None:
            cost.execution.quantizer = case.quantization.method
        selected.benchmarks.input_path = prefix / selected.benchmarks.input_path
        selected.benchmarks.output_path = prefix / selected.benchmarks.output_path
        selected.run.modules = [
            module
            for module in self.config.run.modules or []
            if module not in self.ACQUISITION
            and (case.quantization is not None or module not in self.QUANTIZATION)
        ]
        return selected

    def run(self) -> None:
        from src.pipeline_runner import PipelineRunner

        selected = [(case, self.case_config(case)) for case in self.settings.cases]
        modules: list[PipelineModule] = self.config.run.modules or []
        if "prepare_quantizer" in modules:
            for case, config in selected:
                if (
                    case.quantization is not None
                    and case.quantization.method != "smoothquant"
                ):
                    QuantizerSourcePipeline.for_config(config).prepare()
        # These files are the only handoff shared by cases. There is no live model bus
        # across variants, and upstream package namespaces cannot leak between runs.
        PipelineRunner(self.config, ModelDownloader(), DatasetDownloader()).run(
            list(modules)
        )
        root = PathUtils.resolve(self.config.top_level_path, self.settings.output_path)
        root.mkdir(parents=True, exist_ok=True)
        status = GrowingCSVWriter(
            root / "run_status.csv",
            ["model", "variant", "method", "config_file", "log_file", "return_code"],
        )
        for case, config in selected:
            folder = root / case.variant
            folder.mkdir(parents=True, exist_ok=True)
            config_file, log_file = folder / "config.yaml", folder / "pipeline.log"
            config_file.write_text(
                yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
            )
            if not config.run.modules:
                logging.warning(
                    "No case stages selected after acquisition: %s", case.variant
                )
                continue
            print(f"Running {case.variant}; log: {log_file}", flush=True)
            with log_file.open("a") as stream:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.pipeline_runner",
                        "--config",
                        str(config_file),
                    ],
                    cwd=Path(__file__).resolve().parents[2],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            status.write(
                {
                    "model": config.run.model,
                    "variant": case.variant,
                    "method": case.quantization.method
                    if case.quantization is not None
                    else "full",
                    "config_file": str(config_file),
                    "log_file": str(log_file),
                    "return_code": 0,
                }
            )
            print(f"Completed {case.variant}", flush=True)
