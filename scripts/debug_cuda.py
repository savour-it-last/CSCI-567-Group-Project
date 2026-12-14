"""One-file real-model diagnostics; production algorithms and settings stay intact."""

import argparse
import inspect
import json
import logging
import math
import subprocess
import sys
from contextlib import nullcontext
from importlib import import_module, metadata
from pathlib import Path
from time import time
from types import FrameType, TracebackType
from typing import Any, TextIO

import yaml
from pydantic import BaseModel, Field, PositiveInt

from scripts.check_cuda_pipeline_real import CUDASmokeConfig, CUDASmokePipelineRunner
from scripts.check_nvidia_real import NvidiaSmokeCheck
from scripts.reproduction import ReproductionCLI
from src.models.config import TopLevelConfig
from src.models.model_loader import HuggingFaceModelLoader
from src.pipeline_runner import ModelLoadingPipelineRunner, PipelineCLI
from src.pipelines.matrix import QuantizationMatrixPipelineRunner


class QuantizationMiniSettings(BaseModel):
    models: list[str] = Field(min_length=1)
    variants: list[str] = Field(min_length=1)
    repetitions: PositiveInt
    detect_anomaly: bool


class CUDADiagnosticConfig(CUDASmokeConfig):
    cuda_mini: QuantizationMiniSettings | None = None


class TrainingTrace:
    """Observe real optimizer/scaler/precision boundaries without replacing them.

    GPU scalar reads synchronize execution: these diagnostic timings must never
    be used as paper results. The regular smoke path has no instrumentation.
    """

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.torch = import_module("torch")
        self.names: dict[int, str] = {}
        self.steps = 0
        self.scaler_steps: dict[int, int] = {}
        self.hooks: list[Any] = []
        self.previous = sys.getprofile()
        self.targets = {
            inspect.unwrap(self.torch.nn.Module.half).__code__: "half",
            inspect.unwrap(self.torch.nn.Module.float).__code__: "float",
            inspect.unwrap(self.torch.amp.GradScaler.step).__code__: "scaler_step",
            inspect.unwrap(self.torch.amp.GradScaler.update).__code__: "scaler_update",
        }

    def emit(self, event: str, **values: Any) -> None:
        self.stream.write(
            json.dumps({"event": event, "time": time(), **values}, allow_nan=False)
            + "\n"
        )
        self.stream.flush()

    @staticmethod
    def finite(value: float) -> float | str:
        return value if math.isfinite(value) else str(value)

    def clipping(self, parameters: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, parameter in parameters:
            if "bound_factor" not in name:
                continue
            value = parameter.detach().float()
            result[name] = {
                "dtype": str(parameter.dtype),
                "finite": bool(self.torch.isfinite(value).all()),
                # Upstream initializes these clipping factors to exactly four.
                "changed_elements": int((value != 4).sum().item()),
                "max_delta_from_initial": self.finite(
                    float((value - 4).abs().max().item())
                ),
            }
        return result

    def optimizer_parameters(self, optimizer: Any) -> list[tuple[str, Any]]:
        return [
            (self.names.get(id(parameter), f"parameter_{index}_{offset}"), parameter)
            for index, group in enumerate(optimizer.param_groups)
            for offset, parameter in enumerate(group["params"])
        ]

    def before_step(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        parameters = self.optimizer_parameters(optimizer)
        gradients = [p.grad.detach() for _, p in parameters if p.grad is not None]
        self.emit(
            "optimizer_before_step",
            optimizer=type(optimizer).__name__,
            gradient_tensors=len(gradients),
            nonfinite_gradient_tensors=sum(
                not bool(self.torch.isfinite(gradient).all()) for gradient in gradients
            ),
            max_abs_gradient=self.finite(
                max((float(g.abs().max().item()) for g in gradients), default=0.0)
            ),
            clipping=self.clipping(parameters),
        )

    def after_step(self, optimizer: Any, args: Any, kwargs: Any) -> None:
        self.steps += 1
        self.emit(
            "optimizer_after_step",
            actual_optimizer_steps=self.steps,
            clipping=self.clipping(self.optimizer_parameters(optimizer)),
        )

    def profile(self, frame: FrameType, event: str, arg: Any) -> None:
        kind = self.targets.get(frame.f_code)
        if kind is None or event not in {"call", "return"}:
            return
        owner = frame.f_locals["self"]
        if kind in {"half", "float"}:
            parameters = list(owner.named_parameters())
            self.names.update((id(p), name) for name, p in parameters)
            clipping = self.clipping(parameters)
            if clipping:
                self.emit(f"{kind}_{event}", clipping=clipping)
            return
        values: dict[str, Any] = {
            "scale": self.finite(float(owner.get_scale())),
            "actual_optimizer_steps": self.steps,
        }
        if kind == "scaler_step":
            if event == "call":
                self.scaler_steps[id(frame)] = self.steps
                optimizer = frame.f_locals["optimizer"]
                gradients = [
                    p.grad
                    for _, p in self.optimizer_parameters(optimizer)
                    if p.grad is not None
                ]
                values["nonfinite_scaled_gradient_tensors"] = sum(
                    not bool(self.torch.isfinite(g).all()) for g in gradients
                )
            else:
                values["optimizer_step_executed"] = self.steps > self.scaler_steps.pop(
                    id(frame)
                )
        self.emit(f"{kind}_{event}", **values)

    def __enter__(self) -> "TrainingTrace":
        if self.previous is not None:
            raise RuntimeError(
                "Disable the existing Python profiler before diagnostics"
            )
        optimizer = import_module("torch.optim.optimizer")
        self.hooks = [
            optimizer.register_optimizer_step_pre_hook(self.before_step),
            optimizer.register_optimizer_step_post_hook(self.after_step),
        ]
        self.emit("trace_started", measurements="instrumented, not paper-comparable")
        sys.setprofile(self.profile)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        sys.setprofile(self.previous)
        for hook in self.hooks:
            hook.remove()
        self.emit(
            "trace_finished",
            actual_optimizer_steps=self.steps,
            error=str(error) if error is not None else None,
        )


class CUDADiagnostics(CUDASmokePipelineRunner):
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def save_report(self, root: Path) -> None:
        (root / "diagnostics.json").write_text(
            json.dumps(
                {
                    "status": "passed"
                    if self.results
                    and all(row["status"] == "passed" for row in self.results)
                    else "incomplete_or_failed",
                    "measurements": "instrumented diagnostics, not paper-comparable",
                    "checks": self.results,
                },
                indent=2,
            )
            + "\n"
        )

    def job(
        self,
        root: Path,
        name: str,
        config: TopLevelConfig,
        folder: Path,
        mode: str = "pipeline",
    ) -> bool:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "config.yaml"
        path.write_text(yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False))
        log = folder / f"{mode}.log"
        record: dict[str, Any] = {
            "name": name,
            "status": "running",
            "config": str(path),
            "log": str(log),
        }
        self.results.append(record)
        self.save_report(root)
        print(f"Running {name}: {log}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.debug_cuda",
                    "--config",
                    str(path),
                    "--stage",
                    mode,
                ],
                cwd=self.ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        record.update(
            return_code=result.returncode,
            status="passed" if result.returncode == 0 else "failed",
        )
        self.save_report(root)
        print(f"{record['status'].upper()}: {name}", flush=True)
        if result.returncode:
            print("\n".join(log.read_text().splitlines()[-20:]), flush=True)
        return result.returncode == 0

    def blocked(self, root: Path, name: str, reason: str) -> None:
        self.results.append({"name": name, "status": "blocked", "reason": reason})
        self.save_report(root)
        print(f"BLOCKED: {name}: {reason}", flush=True)

    def mini_config(self, config: CUDADiagnosticConfig) -> CUDADiagnosticConfig:
        self.validate(config)
        settings = config.cuda_mini
        if settings is None:
            raise ValueError("Configure cuda_mini for the quantization-only diagnostic")
        selected = config.model_copy(deep=True)
        assert selected.run.matrix is not None
        available = {case.variant: case for case in selected.run.matrix.cases}
        if (
            len(set(settings.models)) != len(settings.models)
            or len(set(settings.variants)) != len(settings.variants)
            or any(model not in config.models for model in settings.models)
            or any(name not in available for name in settings.variants)
        ):
            raise ValueError("Mini models/variants must be unique configured names")
        selected.cuda_smoke.models = list(settings.models)
        selected.run.matrix.cases = [available[name] for name in settings.variants]
        if any(case.quantization is None for case in selected.run.matrix.cases):
            raise ValueError("Mini variants must select actual quantization methods")
        selected.run.modules = [
            "prepare_quantizer",
            "experiment_quantization_cost",
            "quantize",
        ]
        cost = selected.experiments.quantization_cost
        if cost is None:
            raise ValueError("Configure quantization calibration inputs")
        cost.execution.repetitions = settings.repetitions
        cost.execution.record_limit = settings.repetitions
        selected.run.datasets = [cost.dataset]
        return selected

    def run_mini(self, config: CUDADiagnosticConfig) -> None:
        config = self.mini_config(config)
        root = config.top_level_path
        root.mkdir(parents=True, exist_ok=False)
        self.job(root, "environment", config, root / "environment", "environment")
        for model in config.cuda_smoke.models:
            selected = self.model_config(config, model)
            matrix = QuantizationMatrixPipelineRunner(selected)
            assert selected.run.matrix is not None
            acquisition = selected.model_copy(deep=True)
            acquisition.run.matrix = None
            acquisition.quantization = None
            acquisition.run.modules = ["model", "datasets", "verify"]
            acquired = self.job(
                root,
                f"{model}/acquisition",
                acquisition,
                selected.top_level_path / "acquisition",
            )
            for case in selected.run.matrix.cases:
                name = f"{model}/{case.variant}"
                if not acquired:
                    self.blocked(root, name, "Acquisition failed")
                    continue
                value = matrix.case_config(case)
                value.run.modules = ["prepare_quantizer", *(value.run.modules or [])]
                folder = (
                    selected.top_level_path
                    / selected.run.matrix.output_path
                    / case.variant
                )
                passed = self.job(
                    root,
                    name + "/quantization",
                    value,
                    folder / "quantization",
                    "quantization",
                )
                if passed:
                    restored = value.model_copy(deep=True)
                    restored.run.modules = ["load"]
                    self.job(
                        root,
                        name + "/checkpoint_reload",
                        restored,
                        folder / "checkpoint_reload",
                    )
                else:
                    self.blocked(
                        root, name + "/checkpoint_reload", "Quantization failed"
                    )
        self.save_report(root)
        print(f"Quantization-only summary: {root / 'diagnostics.json'}", flush=True)
        if any(row["status"] != "passed" for row in self.results):
            raise SystemExit(1)

    def run_case(
        self, root: Path, name: str, config: TopLevelConfig, folder: Path
    ) -> bool:
        # Experiments are independent after checkpoint creation. A scoring failure
        # must not hide the other experiment types for the same model/variant.
        phases = {
            "quantization": {
                "prepare_quantizer",
                "experiment_quantization_cost",
                "quantize",
            },
            "accuracy": {"experiment_accuracy", "accuracy"},
            "perplexity": {"experiment_perplexity", "perplexity"},
            "inference": {"experiment_inference", "inference"},
            "cost_benchmark": {"quantization_cost"},
        }
        ready, passed = True, True
        for phase, modules in phases.items():
            selected = config.model_copy(deep=True)
            selected.run.modules = [m for m in config.run.modules or [] if m in modules]
            if not selected.run.modules:
                continue
            if not ready:
                self.blocked(
                    root, name + "/" + phase, "Quantization/checkpoint creation failed"
                )
                continue
            successful = self.job(root, name + "/" + phase, selected, folder / phase)
            passed = passed and successful
            if phase == "quantization":
                ready = successful
        if ready:
            generated = self.job(
                root, name + "/generation", config, folder / "generation", "generate"
            )
            passed = passed and generated
        else:
            self.blocked(
                root, name + "/generation", "Quantization/checkpoint creation failed"
            )
        if passed:
            passed = self.job(root, name + "/restore_audit", config, folder, "audit")
        else:
            self.blocked(root, name + "/restore_audit", "Production case incomplete")
        self.results.append({"name": name, "status": "passed" if passed else "failed"})
        self.save_report(root)
        return passed

    def run_suite(self, config: CUDASmokeConfig) -> None:
        self.validate(config)
        root = config.top_level_path
        root.mkdir(parents=True, exist_ok=False)
        self.job(root, "environment", config, root / "environment", "environment")
        self.job(
            root, "CUDA/Hadamard preflight", config, root / "preflight", "preflight"
        )
        succeeded: set[tuple[str, str]] = set()
        for model in config.cuda_smoke.models:
            selected = self.model_config(config, model)
            matrix = QuantizationMatrixPipelineRunner(selected)
            assert selected.run.matrix is not None
            acquisition = selected.model_copy(deep=True)
            acquisition.run.matrix = None
            acquisition.quantization = None
            acquisition.run.modules = ["model", "datasets", "verify"]
            acquired = self.job(
                root,
                f"{model}/acquisition",
                acquisition,
                selected.top_level_path / "acquisition",
            )
            for case in selected.run.matrix.cases:
                name = f"{model}/{case.variant}"
                if not acquired:
                    self.blocked(root, name, "Model/dataset acquisition failed")
                    continue
                value = matrix.case_config(case)
                if case.quantization is not None:
                    value.run.modules = [
                        "prepare_quantizer",
                        *(value.run.modules or []),
                    ]
                folder = (
                    selected.top_level_path
                    / selected.run.matrix.output_path
                    / case.variant
                )
                passed = self.run_case(root, name, value, folder)
                if passed:
                    succeeded.add((model, case.variant))
        assert config.run.matrix is not None
        for name, comparison in self.comparisons(config):
            required = {
                (model, case.variant)
                for model in config.cuda_smoke.models
                for case in config.run.matrix.cases
                if name == "quality_inference"
                or (
                    case.quantization is not None
                    and name
                    == f"quantization_w{case.quantization.settings.weight_bits}"
                )
            }
            if required <= succeeded:
                self.job(
                    root,
                    "comparisons/" + name,
                    comparison,
                    root / "comparison_configs" / name,
                )
            else:
                self.blocked(
                    root,
                    "comparisons/" + name,
                    f"Missing successful cases: {sorted(required - succeeded)}",
                )
        self.save_report(root)
        print(f"Diagnostic summary: {root / 'diagnostics.json'}", flush=True)
        if any(row["status"] != "passed" for row in self.results):
            raise SystemExit(1)

    @staticmethod
    def environment(config: CUDASmokeConfig) -> None:
        print(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True),
            flush=True,
        )
        torch = import_module("torch")
        print(
            json.dumps(
                {
                    "python": sys.version,
                    "torch": str(torch.__version__),
                    "compiled_cuda": torch.version.cuda,
                    "visible_devices": torch.cuda.device_count(),
                    "ninja": metadata.version("ninja"),
                },
                indent=2,
            ),
            flush=True,
        )
        ReproductionCLI.validate_environment(config, cuda_only=True)

    @staticmethod
    def generate(config: CUDASmokeConfig, folder: Path) -> None:
        bundle = ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
        response = ReproductionCLI.generate(
            bundle.model, bundle.tokenizer, bundle.device, config.reproduction
        )
        (folder / "response.json").write_text(
            json.dumps(
                {
                    "prompt": config.reproduction.prompt,
                    "response": response,
                    "device": bundle.device,
                },
                indent=2,
            )
            + "\n"
        )
        print(response, flush=True)

    def main(self) -> None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--config", required=True, type=Path)
        parser.add_argument(
            "--stage",
            choices=[
                "environment",
                "preflight",
                "pipeline",
                "audit",
                "generate",
                "quantization",
            ],
        )
        parser.add_argument("--plan", action="store_true")
        parser.add_argument("--quantization-only", action="store_true")
        args = parser.parse_args()
        config = CUDADiagnosticConfig(**yaml.safe_load(args.config.read_text()))
        config.top_level_path = config.top_level_path.resolve()
        if args.plan:
            if args.quantization_only:
                config = self.mini_config(config)
            else:
                self.validate(config)
            assert config.run.matrix is not None
            print(
                json.dumps(
                    {
                        "models": config.cuda_smoke.models,
                        "variants": [c.variant for c in config.run.matrix.cases],
                        "gpu_execution": "not performed",
                    },
                    indent=2,
                )
            )
        elif args.stage == "environment":
            self.environment(config)
        elif args.stage == "preflight":
            print(json.dumps(NvidiaSmokeCheck.check(config), indent=2))
        elif args.stage == "audit":
            self.audit_case(config, args.config.parent)
        elif args.stage == "generate":
            self.generate(config, args.config.parent)
        elif args.stage in {"pipeline", "quantization"}:
            logging.basicConfig(level=logging.INFO)
            sys.argv = ["pipeline", "--config", str(args.config)]
            with (args.config.parent / "training_trace.jsonl").open("w") as stream:
                trace = TrainingTrace(stream)
                anomaly = (
                    trace.torch.autograd.detect_anomaly(check_nan=True)
                    if args.stage == "quantization"
                    and config.cuda_mini is not None
                    and config.cuda_mini.detect_anomaly
                    else nullcontext()
                )
                with trace, anomaly:
                    PipelineCLI().run()
        else:
            if not Path("/.dockerenv").exists():
                raise RuntimeError(
                    "Run through CUDA_SMOKE_DEBUG=1 bash scripts/smoke_cuda.sh"
                )
            if args.quantization_only:
                self.run_mini(config)
            else:
                self.run_suite(config)


if __name__ == "__main__":
    CUDADiagnostics().main()
