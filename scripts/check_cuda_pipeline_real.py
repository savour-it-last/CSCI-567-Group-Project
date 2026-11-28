"""Docker/node smoke orchestration over the real production CLI and saved CSVs."""

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from scripts.check_nvidia_real import NvidiaSmokeCheck
from scripts.reproduction import ReproductionCLI, ReproductionConfig
from src.models.config import TopLevelConfig
from src.models.model_loader import HuggingFaceModelLoader
from src.pipeline_runner import ModelLoadingPipelineRunner, PipelineRunner
from src.pipelines.matrix import QuantizationMatrixPipelineRunner
from src.utils import PathUtils


class CUDASmokeSettings(BaseModel):
    models: list[str] = Field(min_length=1)


class CUDASmokeConfig(ReproductionConfig):
    cuda_smoke: CUDASmokeSettings


class CUDASmokePipelineRunner:
    ROOT = Path(__file__).resolve().parents[1]

    @staticmethod
    def read_rows(path: Path) -> list[dict[str, str]]:
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"Empty smoke result: {path}")
        return rows

    @staticmethod
    def validate(config: CUDASmokeConfig) -> None:
        loading, matrix = config.model_loading, config.run.matrix
        if loading is None or loading.device.split(":")[0] != "cuda" or matrix is None:
            raise ValueError("CUDA smoke requires a CUDA device and variant matrix")
        models = config.cuda_smoke.models
        if len(set(models)) != len(models) or any(
            name not in config.models for name in models
        ):
            raise ValueError("Smoke models must be unique configured model names")
        if config.benchmarks is None or any(
            job is None or not job.params.require_gpu_memory
            for job in (
                config.benchmarks.inference,
                config.benchmarks.quantization_cost,
            )
        ):
            raise ValueError("CUDA smoke requires actual GPU-memory summaries")
        for case in matrix.cases:
            if (
                case.quantization is not None
                and case.quantization.method != "smoothquant"
                and case.quantization.implementation != "cuda"
            ):
                raise ValueError("Every native smoke backend must select CUDA")
        if len([case for case in matrix.cases if case.quantization is None]) != 1:
            raise ValueError("Configure one full-precision reference")
        reference = next(
            case.variant for case in matrix.cases if case.quantization is None
        )
        assert config.benchmarks is not None
        for job in (config.benchmarks.slmq_perf, config.benchmarks.slmq_infer):
            if job is None or job.params.baseline_variant != reference:
                raise ValueError(
                    "Composite reference must match the full-precision case"
                )
        for memory_job in (config.benchmarks.slmq_infer, config.benchmarks.slmq_quant):
            if (
                memory_job is None
                or memory_job.params.memory_measure != "cuda_allocator_peak"
            ):
                raise ValueError("CUDA smoke forbids CPU-memory proxy composites")

    @staticmethod
    def model_config(config: CUDASmokeConfig, model: str) -> TopLevelConfig:
        selected = config.model_copy(deep=True)
        selected.run.model = model
        selected.top_level_path = config.top_level_path / model
        selected.paths.datasets = PathUtils.resolve(
            config.top_level_path, config.paths.datasets
        )
        selected.paths.full_models = PathUtils.resolve(
            config.top_level_path, config.paths.full_models
        )
        return selected

    def execute(self, config: TopLevelConfig, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "config.yaml"
        path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False))
        print(f"Running production config: {path}", flush=True)
        with (folder / "pipeline.log").open("w") as stream:
            subprocess.run(
                [sys.executable, "-m", "src.pipeline_runner", "--config", str(path)],
                cwd=self.ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        return path

    def result_files(
        self, config: CUDASmokeConfig, experiment: str, variants: list[str]
    ) -> list[Path]:
        assert config.run.matrix is not None
        files: list[Path] = []
        for model in config.cuda_smoke.models:
            matrix = QuantizationMatrixPipelineRunner(self.model_config(config, model))
            for case in config.run.matrix.cases:
                if case.variant in variants:
                    selected = matrix.case_config(case)
                    job = getattr(selected.experiments, experiment).execution
                    files.append(
                        PathUtils.resolve(selected.top_level_path, job.output_file)
                    )
        return files

    def comparisons(self, config: CUDASmokeConfig) -> list[tuple[str, TopLevelConfig]]:
        selected = config.model_copy(deep=True)
        matrix = config.run.matrix
        assert matrix is not None and selected.benchmarks is not None
        stage = selected.benchmarks
        stage.input_path = stage.output_path = Path("comparisons")
        stage.skip_existing_outputs = False
        selected.run.matrix = None
        selected.quantization = None
        selected.model_loading = None
        selected.run.modules = [
            "accuracy",
            "perplexity",
            "inference",
            "slmq_perf",
            "slmq_infer",
        ]
        variants = [case.variant for case in matrix.cases]
        for name in ("accuracy", "perplexity", "inference"):
            job = getattr(stage, name)
            if job is None:
                raise ValueError(f"Missing comparison calculator: {name}")
            job.input_files = self.result_files(config, name, variants)
        if (
            stage.slmq_infer is None
            or stage.slmq_quant is None
            or stage.quantization_cost is None
        ):
            raise ValueError(
                "Configure both GPU composite calculators and cost summaries"
            )
        stage.slmq_infer.params.models = config.cuda_smoke.models
        if stage.accuracy is None or stage.slmq_perf is None:
            raise ValueError("Configure paired quality calculators")
        stage.accuracy.params.baseline_variant = stage.slmq_perf.params.baseline_variant
        selected.benchmarks = stage
        outputs: list[tuple[str, TopLevelConfig]] = [("quality_inference", selected)]
        # Normalize each weight width against its own configured method cohort.
        widths = sorted(
            {
                case.quantization.settings.weight_bits
                for case in matrix.cases
                if case.quantization is not None
            }
        )
        for width in widths:
            subset = selected.model_copy(deep=True)
            assert subset.benchmarks is not None
            cost, score = (
                subset.benchmarks.quantization_cost,
                subset.benchmarks.slmq_quant,
            )
            assert cost is not None and score is not None
            names = [
                case.variant
                for case in matrix.cases
                if case.quantization is not None
                and case.quantization.settings.weight_bits == width
            ]
            cost.input_files = self.result_files(config, "quantization_cost", names)
            cost.output_file = Path(f"quantization_cost_w{width}.csv")
            score.input_files = [cost.output_file]
            score.output_file = Path(f"slmq_quant_w{width}.csv")
            score.params.models, score.params.variants = config.cuda_smoke.models, names
            subset.run.modules = ["quantization_cost", "slmq_quant"]
            outputs.append((f"quantization_w{width}", subset))
        return outputs

    def audit_case(self, config: TopLevelConfig, output: Path) -> None:
        if (
            config.model_loading is None
            or config.model_loading.device.split(":")[0] != "cuda"
        ):
            raise ValueError("Case validation requires CUDA")
        report: dict[str, Any] = {}
        for name in ("accuracy", "perplexity", "inference", "quantization_cost"):
            if name == "quantization_cost" and config.quantization is None:
                continue
            job = getattr(config.experiments, name).execution
            rows = self.read_rows(
                PathUtils.resolve(config.top_level_path, job.output_file)
            )
            aliases = job.output_columns.model_dump(exclude_none=True)
            if len({row[aliases["call_id"]] for row in rows}) != len(rows):
                raise AssertionError("Duplicate CUDA call IDs")
            for row in rows:
                if (
                    not row["end_device"].startswith("cuda")
                    or int(row["end_gpu_peak_allocated_bytes"]) <= 0
                ):
                    raise AssertionError("Missing real CUDA observation")
                if (
                    name in {"inference", "quantization_cost"}
                    and int(row[aliases["peak_gpu_memory_bytes"]]) <= 0
                ):
                    raise AssertionError("Missing CUDA measured allocator peak")
                if name == "accuracy" and not math.isfinite(
                    float(row[aliases["log_probability_sum"]])
                ):
                    raise AssertionError("Nonfinite likelihood")
            if (
                name == "accuracy"
                and len({row[aliases["entry_id"]] for row in rows}) != job.record_limit
            ):
                raise AssertionError("Incorrect accuracy smoke question count")
            if name == "perplexity" and len(rows) != job.record_limit:
                raise AssertionError("Incorrect perplexity smoke window count")
            if name == "inference" and Counter(
                row[aliases["phase"]] for row in rows
            ) != {
                "profile": 1,
                "warmup": job.warmup_iterations,
                "measured": job.measured_iterations,
            }:
                raise AssertionError("Incorrect inference smoke phases")
            if name == "quantization_cost":
                if len(rows) != job.repetitions:
                    raise AssertionError("Incorrect quantization repetition count")
                for row in rows:
                    artifact = Path(row["artifact_path"])
                    if not (artifact / "model.pt").is_file():
                        raise FileNotFoundError(artifact)
            report[name] = {"calls": len(rows), "cuda_observations": "passed"}
        # Fresh-process native load, separate from the process that made the artifact.
        bundle = ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
        devices = {str(parameter.device) for parameter in bundle.model.parameters()}
        torch = import_module("torch")
        expected = torch.device(config.model_loading.device)
        if expected.index is None:
            expected = torch.device("cuda", torch.cuda.current_device())
        if devices != {str(expected)}:
            raise AssertionError(f"Native restore used incorrect devices: {devices}")
        report.update(
            status="passed",
            restored_devices=sorted(devices),
            scope="short integration only; not paper-scale accuracy/performance",
        )
        (output / "cuda_validation.json").write_text(json.dumps(report, indent=2))

    def run_suite(self, config: CUDASmokeConfig) -> None:
        self.validate(config)
        if not Path("/.dockerenv").exists():
            raise RuntimeError(
                "Run the CUDA smoke through scripts/smoke_cuda.sh in Docker"
            )
        ReproductionCLI.validate_environment(config, cuda_only=True)
        if config.top_level_path.exists():
            raise FileExistsError(
                "Choose a fresh smoke root; retained outputs will not be overwritten"
            )
        preflight = NvidiaSmokeCheck.check(config)
        config.top_level_path.mkdir(parents=True)
        (config.top_level_path / "nvidia_preflight.json").write_text(
            json.dumps(preflight, indent=2)
        )
        for model in config.cuda_smoke.models:
            selected = self.model_config(config, model)
            self.execute(selected, selected.top_level_path)
            assert selected.run.matrix is not None
            for case in selected.run.matrix.cases:
                folder = (
                    selected.top_level_path
                    / selected.run.matrix.output_path
                    / case.variant
                )
                with (folder / "cuda_validation.log").open("w") as stream:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "scripts.check_cuda_pipeline_real",
                            "--config",
                            str(folder / "config.yaml"),
                            "--audit-case",
                        ],
                        cwd=self.ROOT,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
        for name, comparison in self.comparisons(config):
            self.execute(
                comparison, config.top_level_path / "comparison_configs" / name
            )
        (config.top_level_path / "cuda_smoke_passed.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "models": config.cuda_smoke.models,
                    "scope": "real production CLI, short records, all configured cases and score calculations",
                },
                indent=2,
            )
        )

    def main(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument(
            "--plan",
            action="store_true",
            help="Validate config/derived paths only; execute no GPU work",
        )
        parser.add_argument("--audit-case", action="store_true")
        args = parser.parse_args()
        if args.audit_case:
            self.audit_case(
                PipelineRunner.read_config(args.config), args.config.resolve().parent
            )
            return
        config = CUDASmokeConfig(**yaml.safe_load(args.config.read_text()))
        config.top_level_path = PathUtils.resolve(
            args.config.resolve().parent, config.top_level_path
        )
        self.validate(config)
        if args.plan:
            assert config.run.matrix is not None
            print(
                json.dumps(
                    {
                        "models": config.cuda_smoke.models,
                        "variants": [case.variant for case in config.run.matrix.cases],
                        "comparison_jobs": [
                            name for name, _ in self.comparisons(config)
                        ],
                        "gpu_execution": "not performed",
                    },
                    indent=2,
                )
            )
            return
        self.run_suite(config)


if __name__ == "__main__":
    CUDASmokePipelineRunner().main()
