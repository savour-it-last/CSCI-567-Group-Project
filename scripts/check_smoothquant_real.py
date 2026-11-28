import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from scripts.csv_checks import CSVChecks
from scripts.model_fixture import TinyModelFixture
from src.models.config import ModelConfig, TopLevelConfig
from src.models.model_loader import HuggingFaceModelLoader
from src.pipeline_runner import ModelLoadingPipelineRunner, PipelineRunner
from src.pipelines.quantization import SmoothQuantPipelineRunner
from src.quantizers.smoothquant import SmoothQuantConfig, SmoothQuantizer


class SmoothQuantRealCheck:
    """Actual pipeline CLI, native save/restore and existing benchmark handoff."""

    repository = Path(__file__).resolve().parents[1]

    @staticmethod
    def verify_quantization_math() -> None:
        torch = import_module("torch")
        fake = import_module("smoothquant.fake_quant")
        for bits in (4, 8):
            linear = torch.nn.Linear(4, 2, bias=False)
            weight = torch.tensor([[-3.0, -0.8, 0.2, 2.0], [0.01, -0.32, 0.87, 1.1]])
            linear.weight.data.copy_(weight)
            scale = weight.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / (
                2 ** (bits - 1) - 1
            )
            expected_weight = (weight / scale).round() * scale
            actual = fake.W8A8Linear.from_float(linear, weight_bits=bits)
            torch.testing.assert_close(actual.weight, expected_weight)
            inputs = torch.tensor([[0.37, -1.1, 0.4, 0.0]])
            act_scale = inputs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127
            expected = ((inputs / act_scale).round() * act_scale) @ expected_weight.T
            torch.testing.assert_close(actual(inputs.clone()), expected)

    @staticmethod
    def invoke(path: Path, modules: list[str]) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(path),
                "--modules",
                *modules,
            ],
            cwd=SmoothQuantRealCheck.repository,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return result

    @staticmethod
    def read(path: Path) -> list[dict[str, str]]:
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    @staticmethod
    def snapshot(path: Path) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for file in path.iterdir():
            with file.open("rb") as stream:
                hashes[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return hashes

    def exercise(
        self,
        config: TopLevelConfig,
        root: Path,
        reference_texts: list[str] | None = None,
        explicit_stage: bool = False,
    ) -> None:
        assert config.model_loading is not None and isinstance(
            config.quantization, SmoothQuantConfig
        )
        source = config.experiments.quantization_cost
        assert source is not None and config.benchmarks is not None
        config.model_loading.quantized_path = root / "quantized"
        source.execution.output_file = root / "cost.csv"
        source.execution.repetitions = 1
        source.execution.record_limit = 1
        assert config.experiments.accuracy.execution is not None
        assert config.experiments.perplexity.execution is not None
        assert config.experiments.inference.execution is not None
        for name in ("accuracy", "perplexity", "inference"):
            job = getattr(config.experiments, name).execution
            job.output_file = root / f"{name}.csv"
            job.variant = (
                f"smoothquant_fake_w{config.quantization.settings.weight_bits}a8"
            )
            job.protocol_id = "smoothquant_pipeline_smoke_v1"
            job.record_limit = 1
            job.observer.sampling_interval_seconds = 0.01
            benchmark = getattr(config.benchmarks, name)
            benchmark.input_files = [Path(f"{name}.csv")]
            benchmark.output_file = Path(f"{name}.csv")
        ppl = config.experiments.perplexity.execution
        ppl.window_tokens = 8
        ppl.scoring.max_input_tokens = 8
        inf = config.experiments.inference.execution
        inf.sequence_length, inf.warmup_iterations, inf.measured_iterations = 8, 1, 2
        inf.storage_patterns = ["*.pt"]
        assert config.benchmarks.inference is not None
        inf_params = config.benchmarks.inference.params
        (
            inf_params.sequence_length,
            inf_params.warmup_iterations,
            inf_params.measured_iterations,
        ) = 8, 1, 2
        inf_params.require_gpu_memory = config.model_loading.device.startswith("cuda")
        assert config.benchmarks.quantization_cost is not None
        config.benchmarks.quantization_cost.input_files = [Path("cost.csv")]
        config.benchmarks.quantization_cost.output_file = Path("cost.csv")
        config.benchmarks.quantization_cost.params.expected_repetitions = 1
        config.benchmarks.quantization_cost.params.require_gpu_memory = (
            config.model_loading.device.startswith("cuda")
        )
        config.benchmarks.input_path = root
        config.benchmarks.output_path = root / "benchmarks"
        assert config.benchmarks.accuracy is not None
        # This diagnostic has no paired baseline; it checks quantized accuracy only.
        config.benchmarks.accuracy.params.baseline_variant = None
        path = root / "config.yaml"
        path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
        # No direct quantizer invocation for the system under test.
        self.invoke(
            path,
            ["quantize", "experiment_accuracy"]
            if explicit_stage
            else ["experiment_accuracy"],
        )
        cost = self.read(root / "cost.csv")
        assert len(cost) == 1 and float(cost[0]["quantization_elapsed_s"]) > 0
        assert cost[0]["measurement_scope"] == "in_process"
        artifact = root / "quantized"
        before = self.snapshot(artifact)
        checkpoint = root / "cost.csv"
        cost_bytes = checkpoint.read_bytes()
        self.invoke(path, ["quantize"])
        assert checkpoint.read_bytes() == cost_bytes
        assert before == self.snapshot(artifact)
        # Compare against an independently run in-memory reference before hiding
        # the baseline. This catches missing weights/incorrect reconstruction.
        if reference_texts is not None:
            torch = import_module("torch")
            full = ModelLoadingPipelineRunner(
                config, HuggingFaceModelLoader()
            ).load_full()
            parameters = sum(p.numel() for p in full.model.parameters())
            expected = SmoothQuantizer(config.quantization.settings).quantize(
                full, reference_texts
            )
            actual = SmoothQuantPipelineRunner(config).load(artifact)
            expected_model = cast(Any, expected.bundle.model)
            actual_model = cast(Any, actual.model)
            expected_state = expected_model.state_dict()
            actual_state = actual_model.state_dict()
            assert expected_state.keys() == actual_state.keys()
            for key in expected_state:
                torch.testing.assert_close(actual_state[key], expected_state[key])
            inputs = cast(Any, actual.tokenizer)("water stone", return_tensors="pt").to(
                actual.device
            )
            inputs = {key: inputs[key] for key in ("input_ids", "attention_mask")}
            with torch.inference_mode():
                torch.testing.assert_close(
                    actual_model(**inputs).logits, expected_model(**inputs).logits
                )
            assert actual.parameter_count == parameters
            # The saved artifact must suffice for subsequent fresh processes.
            full_path, _ = ModelLoadingPipelineRunner(
                config, HuggingFaceModelLoader()
            ).full_paths()
            full_path.rename(full_path.with_name(full_path.name + "_hidden"))
            calibration_path = config.top_level_path / "datasets/wikitext2"
            hidden_data = calibration_path.with_name("wikitext2_hidden")
            calibration_path.rename(hidden_data)
            self.invoke(path, ["load"])
            hidden_data.rename(calibration_path)
        for name in ("accuracy", "perplexity", "inference"):
            output = root / f"{name}.csv"
            first = self.read(output) if output.exists() else []
            if not first:
                self.invoke(path, [f"experiment_{name}"])
                first = self.read(output)
            self.invoke(path, [f"experiment_{name}"])
            complete = self.read(output)
            CSVChecks.preserved(first, complete)
            assert len(complete) > len(first)
            assert len({row["call_id"] for row in complete}) == len(complete)
            if name == "accuracy":
                assert len({row["entry_id"] for row in complete}) == 2
            if name == "inference":
                assert [row["phase"] for row in complete].count("measured") == 2
                if reference_texts is not None:
                    assert all(
                        int(row["parameter_count"]) == parameters for row in complete
                    )
                saved = output.read_bytes()
                skipped = self.invoke(path, ["experiment_inference"])
                assert "model loading skipped" in skipped.stderr
                assert output.read_bytes() == saved
        self.invoke(path, ["accuracy", "perplexity", "inference", "quantization_cost"])
        for name in ("accuracy", "perplexity", "inference", "cost"):
            assert self.read(root / "benchmarks" / f"{name}.csv")
        print(
            f"{config.run.model} W{config.quantization.settings.weight_bits}A8: quantize -> atomic artifact -> fresh-process restore -> all three experiments/resume -> benchmarks passed",
            flush=True,
        )

    def tiny(self) -> None:
        self.verify_quantization_math()
        torch, transformers = import_module("torch"), import_module("transformers")
        datasets = import_module("datasets")
        with tempfile.TemporaryDirectory(prefix="smoothquant-real-") as temporary:
            root = Path(temporary)
            os.environ.update(
                HF_HOME=str(root / "cache"),
                HF_HUB_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
            )
            texts = ["water stone " * 12, "stone water " * 12]
            cases: tuple[tuple[str, Literal[4, 8]], ...] = (
                ("llama", 8),
                ("llama", 4),
                ("qwen2", 8),
                ("qwen2", 4),
            )
            for family, bits in cases:
                folder = root / f"{family}_w{bits}"
                folder.mkdir()
                checkpoint = folder / "full"
                vocabulary = TinyModelFixture.create(checkpoint)
                torch.manual_seed(7)
                factory = (
                    transformers.LlamaConfig
                    if family == "llama"
                    else transformers.Qwen2Config
                )
                architecture = factory(
                    vocab_size=vocabulary,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    max_position_embeddings=128,
                )
                transformers.AutoModelForCausalLM.from_config(
                    architecture
                ).save_pretrained(checkpoint)
                config = PipelineRunner.read_config(
                    self.repository / "configs/acquisition.yaml"
                )
                config.top_level_path = folder
                config.run.model = family
                config.models = {
                    family: ModelConfig(
                        source=f"synthetic/{family}",
                        revision="seed7",
                        folder=checkpoint,
                        allow_patterns=["*.json", "*.safetensors"],
                    )
                }
                assert config.model_loading is not None
                config.model_loading.device, config.model_loading.dtype = (
                    "cpu",
                    "float32",
                )
                assert config.experiments.quantization_cost is not None
                cost = config.experiments.quantization_cost.execution
                cost.calibration_record_limit, cost.minimum_text_characters = 2, 1
                cost.calibration_shuffle_seed = None
                assert config.quantization is not None
                config.quantization.settings.weight_bits = bits
                config.quantization.settings.calibration_max_length = 32
                datasets.DatasetDict(
                    {
                        "train": datasets.Dataset.from_dict({"text": texts}),
                        "test": datasets.Dataset.from_dict({"text": texts}),
                    }
                ).save_to_disk(str(folder / "datasets/wikitext2"))
                rows = [
                    {
                        "id": f"q{i}",
                        "question": "water ?",
                        "choices": {"text": ["water", "stone"], "label": ["A", "B"]},
                        "answerKey": "A",
                    }
                    for i in range(2)
                ]
                datasets.DatasetDict(
                    {"test": datasets.Dataset.from_list(rows)}
                ).save_to_disk(str(folder / "datasets/arc_easy"))
                self.exercise(config, folder, texts, explicit_stage=family == "llama")
        print(
            "Temporary synthetic checkpoints, artifacts and outputs removed; not a paper result"
        )

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path)
        parser.add_argument("--tiny", action="store_true")
        parser.add_argument("--calibration-samples", type=int, default=2)
        parser.add_argument("--calibration-length", type=int, default=32)
        args = parser.parse_args()
        if args.tiny:
            self.tiny()
        elif args.config is not None:
            with tempfile.TemporaryDirectory(
                prefix="smoothquant-configured-"
            ) as temporary:
                config = PipelineRunner.read_config(args.config)
                assert (
                    config.quantization is not None
                    and config.experiments.quantization_cost is not None
                )
                config.experiments.quantization_cost.execution.calibration_record_limit = args.calibration_samples
                config.quantization.settings.calibration_max_length = (
                    args.calibration_length
                )
                self.exercise(config, Path(temporary))
            print(
                "Temporary quantized artifact and result files removed; saved source inputs retained"
            )
        else:
            parser.error("Select --tiny or --config with saved model and dataset paths")


if __name__ == "__main__":
    SmoothQuantRealCheck().run()
