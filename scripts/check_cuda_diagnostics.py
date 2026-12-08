"""Local routing and real CPU-Torch checks; these do not claim CUDA validation."""

import io
import json
import os
import subprocess
import sys
import unittest
import warnings
from contextlib import redirect_stderr
from importlib import import_module, util
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from scripts.check_cuda_pipeline_real import CUDASmokeConfig
from scripts.debug_cuda import CUDADiagnosticConfig, CUDADiagnostics, TrainingTrace


class CUDADiagnosticChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.path = (
            Path(__file__).resolve().parents[1]
            / "configs/all_quantizers_cuda_smoke.yaml"
        )
        self.config = CUDASmokeConfig(**yaml.safe_load(self.path.read_text()))

    def test_failed_cases_do_not_hide_other_models_or_variants(self) -> None:
        # The first case fails after environment, preflight and acquisition pass.
        # Other real CLI calls are represented solely by subprocess exit codes.
        calls: list[list[str]] = []

        def execute(
            command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            calls.append(command)
            failed = len(calls) == 4
            return subprocess.CompletedProcess(command, 1 if failed else 0)

        with TemporaryDirectory() as directory:
            self.config.top_level_path = Path(directory) / "run"
            runner = CUDADiagnostics()
            with (
                patch("scripts.debug_cuda.subprocess.run", side_effect=execute),
                self.assertRaises(SystemExit),
            ):
                runner.run_suite(self.config)
            report = json.loads(
                (self.config.top_level_path / "diagnostics.json").read_text()
            )
            cases = [
                row
                for row in report["checks"]
                if row["name"].count("/") == 1
                and row["name"].split("/")[0] in self.config.cuda_smoke.models
                and not row["name"].endswith("/acquisition")
            ]
            self.assertEqual(len(cases), 14)
            self.assertEqual(sum(row["status"] == "failed" for row in cases), 1)
            self.assertTrue(
                any(row["name"] == "qwen05b/omniquant_w4a8" for row in cases)
            )
            self.assertEqual(report["status"], "incomplete_or_failed")
            phases = {row["name"]: row["status"] for row in report["checks"]}
            self.assertEqual(phases["smollm135m/fp16/accuracy"], "failed")
            self.assertEqual(phases["smollm135m/fp16/perplexity"], "passed")
            self.assertEqual(phases["smollm135m/fp16/inference"], "passed")
            comparisons = [
                r for r in report["checks"] if r["name"].startswith("comparisons/")
            ]
            self.assertTrue(comparisons)
            self.assertEqual(comparisons[0]["status"], "blocked")
            self.assertTrue(all(r["status"] == "passed" for r in comparisons[1:]))

    def test_failed_quantization_blocks_only_its_consumers(self) -> None:
        config = self.config.model_copy(deep=True)
        config.cuda_smoke.models = [config.cuda_smoke.models[0]]
        assert config.run.matrix is not None
        config.run.matrix.cases = config.run.matrix.cases[:2]
        count = 0

        def execute(
            command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            nonlocal count
            count += 1
            mode = command[-1]
            failed = "smoothquant_w8a8/quantization/" in command[-3]
            return subprocess.CompletedProcess(
                command, 1 if failed and mode == "pipeline" else 0
            )

        with TemporaryDirectory() as directory:
            config.top_level_path = Path(directory) / "run"
            runner = CUDADiagnostics()
            with patch("scripts.debug_cuda.subprocess.run", side_effect=execute):
                with self.assertRaises(SystemExit):
                    runner.run_suite(config)
            phases = {row["name"]: row["status"] for row in runner.results}
            self.assertEqual(
                phases["smollm135m/smoothquant_w8a8/quantization"], "failed"
            )
            self.assertEqual(phases["smollm135m/smoothquant_w8a8/accuracy"], "blocked")
            self.assertEqual(
                phases["smollm135m/smoothquant_w8a8/generation"], "blocked"
            )
            self.assertEqual(phases["smollm135m/fp16"], "passed")

    def test_full_success_runs_audits_and_composites_and_preserves_inputs(self) -> None:
        original = self.config.model_dump()
        with TemporaryDirectory() as directory:
            self.config.top_level_path = Path(directory) / "run"
            with patch("scripts.debug_cuda.subprocess.run") as process:
                process.return_value.returncode = 0
                runner = CUDADiagnostics()
                runner.run_suite(self.config)
            self.assertTrue(all(row["status"] == "passed" for row in runner.results))
            self.assertEqual(
                sum("/restore_audit" in r["name"] for r in runner.results), 14
            )
            self.assertEqual(
                sum(r["name"].endswith("/generation") for r in runner.results), 14
            )
            self.assertEqual(
                sum(r["name"].startswith("comparisons/") for r in runner.results), 3
            )
            with self.assertRaises(FileExistsError):
                runner.run_suite(self.config)
        actual = self.config.model_dump()
        actual["top_level_path"] = original["top_level_path"]
        self.assertEqual(actual, original)

    def test_plan_does_not_import_model_libraries(self) -> None:
        command = (
            "import sys; from scripts.debug_cuda import CUDADiagnostics; "
            f"sys.argv=['debug','--config',{str(self.path)!r},'--plan']; "
            "CUDADiagnostics().main(); assert 'torch' not in sys.modules; "
            "assert 'transformers' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", command], check=True, capture_output=True)

    def test_mini_keeps_amp_and_algorithm_settings_and_runs_no_experiments(
        self,
    ) -> None:
        config = CUDADiagnosticConfig(**yaml.safe_load(self.path.read_text()))
        original = config.model_dump()
        runner = CUDADiagnostics()
        mini = runner.mini_config(config)
        self.assertEqual(mini.cuda_smoke.models, ["smollm135m"])
        assert (
            mini.run.matrix is not None
            and mini.experiments.quantization_cost is not None
        )
        self.assertEqual(
            [c.variant for c in mini.run.matrix.cases],
            ["omniquant_w8a8", "omniquant_w4a8"],
        )
        self.assertEqual(mini.experiments.quantization_cost.execution.repetitions, 1)
        for case in mini.run.matrix.cases:
            assert case.quantization is not None
            self.assertFalse(
                case.quantization.model_dump()["settings"]["deactivate_amp"]
            )
        self.assertEqual(config.model_dump(), original)
        self.assertEqual(
            set(mini.run.modules or []),
            {"prepare_quantizer", "experiment_quantization_cost", "quantize"},
        )

    def test_mini_continues_second_width_and_only_reloads_successful_checkpoint(
        self,
    ) -> None:
        config = CUDADiagnosticConfig(**yaml.safe_load(self.path.read_text()))

        def execute(
            command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            failed = "omniquant_w8a8/quantization/" in command[-3]
            return subprocess.CompletedProcess(command, 1 if failed else 0)

        with TemporaryDirectory() as directory:
            config.top_level_path = Path(directory) / "run"
            runner = CUDADiagnostics()
            with patch("scripts.debug_cuda.subprocess.run", side_effect=execute):
                with self.assertRaises(SystemExit):
                    runner.run_mini(config)
            phases = {row["name"]: row["status"] for row in runner.results}
            self.assertEqual(phases["smollm135m/omniquant_w8a8/quantization"], "failed")
            self.assertEqual(
                phases["smollm135m/omniquant_w8a8/checkpoint_reload"], "blocked"
            )
            self.assertEqual(phases["smollm135m/omniquant_w4a8/quantization"], "passed")
            self.assertEqual(
                phases["smollm135m/omniquant_w4a8/checkpoint_reload"], "passed"
            )
            self.assertEqual(len(phases), 6)

    def test_host_wrapper_retains_build_and_failure_output_and_exit_code(self) -> None:
        # Test doubles exercise only shell routing; no Docker daemon or GPU runs.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            commands = root / "bin"
            commands.mkdir()
            for name, body in {
                "uname": "echo Linux",
                "nvidia-smi": "echo test-only-device-placeholder",
                "docker": (
                    'case "$1" in\n'
                    "info) exit 0 ;;\n"
                    "build) echo TEST_BUILD_OUTPUT ;;\n"
                    'run) echo TEST_RUNTIME_FAILURE "$@"; exit 7 ;;\n'
                    "esac"
                ),
            }.items():
                path = commands / name
                path.write_text("#!/bin/sh\n" + body + "\n")
                path.chmod(0o700)
            output = root / "results"
            result = subprocess.run(
                ["bash", "scripts/smoke_cuda.sh", str(output), str(self.path)],
                cwd=self.path.parents[1],
                env={
                    **os.environ,
                    "PATH": f"{commands}:{os.environ['PATH']}",
                    "CUDA_SMOKE_DEBUG": "1",
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 7, result.stderr)
            log = (output / "tests.log").read_text()
            self.assertIn("TEST_BUILD_OUTPUT", log)
            self.assertIn("TEST_RUNTIME_FAILURE", log)
            self.assertIn("scripts.debug_cuda", log)

    @unittest.skipUnless(util.find_spec("torch"), "Optional real CPU Torch check")
    def test_mini_anomaly_detection_identifies_nan_backward_operation(self) -> None:
        torch = import_module("torch")

        def invalid_backward() -> None:
            parameter = torch.nn.Parameter(torch.tensor([0.0]))
            # Finite forward value, NaN derivative: the failure we must localize.
            parameter.sqrt().square().sum().backward()

        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text(self.path.read_text())
            errors = io.StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    ["debug", "--config", str(config), "--stage", "quantization"],
                ),
                patch(
                    "scripts.debug_cuda.PipelineCLI.run", side_effect=invalid_backward
                ),
                redirect_stderr(errors),
                warnings.catch_warnings(),
                self.assertRaisesRegex(RuntimeError, "SqrtBackward0"),
            ):
                warnings.simplefilter("always")
                CUDADiagnostics().main()
            self.assertIn("Traceback of forward call", errors.getvalue())
            rows = [
                json.loads(line)
                for line in (config.parent / "training_trace.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertIn("SqrtBackward0", rows[-1]["error"])

    @unittest.skipUnless(util.find_spec("torch"), "Optional real CPU Torch check")
    def test_trace_observes_real_updates_and_fp16_rounding_without_changing_them(
        self,
    ) -> None:
        torch = import_module("torch")
        model = torch.nn.Module()
        model.register_parameter(
            "upbound_factor", torch.nn.Parameter(torch.tensor([4.0001]))
        )
        stream = io.StringIO()
        previous = sys.getprofile()
        with TrainingTrace(stream):
            model.half()
            model.float()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            (model.upbound_factor - 3).square().sum().backward()
            optimizer.step()
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        half = [row for row in rows if row["event"].startswith("half_")]
        self.assertEqual(half[0]["clipping"]["upbound_factor"]["changed_elements"], 1)
        self.assertEqual(half[1]["clipping"]["upbound_factor"]["changed_elements"], 0)
        self.assertEqual(rows[-1]["actual_optimizer_steps"], 1)
        self.assertAlmostEqual(model.upbound_factor.item(), 3.98, places=5)
        self.assertIs(sys.getprofile(), previous)

    @unittest.skipUnless(util.find_spec("torch"), "Optional real CPU Torch check")
    def test_trace_identifies_real_amp_skipped_steps_and_restores_on_failure(
        self,
    ) -> None:
        torch = import_module("torch")
        parameter = torch.nn.Parameter(torch.tensor([4.0]))
        optimizer = torch.optim.SGD([parameter], lr=0.01)
        scaler = torch.amp.GradScaler("cpu")
        stream = io.StringIO()
        previous = sys.getprofile()
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with TrainingTrace(stream):
                scaler.scale((parameter * float("inf")).sum()).backward()
                scaler.step(optimizer)
                scaler.update()
                raise RuntimeError("test failure")
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        step = next(row for row in rows if row["event"] == "scaler_step_return")
        self.assertFalse(step["optimizer_step_executed"])
        self.assertEqual(parameter.item(), 4.0)
        self.assertEqual(rows[-1]["actual_optimizer_steps"], 0)
        self.assertEqual(rows[-1]["error"], "test failure")
        self.assertIs(sys.getprofile(), previous)


if __name__ == "__main__":
    unittest.main()
