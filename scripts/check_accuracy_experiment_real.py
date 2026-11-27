import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path

import yaml

from src.models.config import ModelConfig
from src.pipeline_runner import PipelineRunner


class RealAccuracyExperimentCheck:
    """CPU fixture oracle or one configured real question; never a full benchmark."""

    @staticmethod
    def invoke(
        config: Path, modules: list[str], environment: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(config),
                "--modules",
                *modules,
            ],
            env=environment,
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

    def tiny(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="accuracy-real-fixture-") as temporary:
            root = Path(temporary).resolve()
            os.environ["HF_HOME"] = str(root / "hf_cache")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            torch = import_module("torch")
            transformers = import_module("transformers")
            tokenizers = import_module("tokenizers")
            datasets = import_module("datasets")
            checkpoint = root / "checkpoint"
            vocabulary = {
                "[UNK]": 0,
                "[EOS]": 1,
                "water": 2,
                "stone": 3,
                "Question": 4,
                "Answer": 5,
                ":": 6,
                "?": 7,
            }
            tokenizer = tokenizers.Tokenizer(
                tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]")
            )
            tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
            transformers.PreTrainedTokenizerFast(
                tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]"
            ).save_pretrained(checkpoint)
            architecture = transformers.Qwen2Config(
                vocab_size=len(vocabulary),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=32,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=1,
            )
            model = transformers.Qwen2ForCausalLM(architecture)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            model.save_pretrained(checkpoint)
            rows = [
                {
                    "id": "q1",
                    "question": "Which is liquid?",
                    "choices": {"text": ["water", "stone"], "label": ["A", "B"]},
                    "answerKey": "A",
                },
                {
                    "id": "q2",
                    "question": "Which is solid?",
                    "choices": {"text": ["water", "stone"], "label": ["A", "B"]},
                    "answerKey": "B",
                },
            ]
            data = datasets.DatasetDict({"test": datasets.Dataset.from_list(rows)})
            data.save_to_disk(str(root / "datasets/arc_easy"))
            config = PipelineRunner.read_config(repository / "configs/acquisition.yaml")
            config.top_level_path = root
            config.run.model = "synthetic"
            config.models = {
                "synthetic": ModelConfig(
                    source="synthetic/qwen2",
                    revision="synthetic",
                    folder=Path("checkpoint"),
                    allow_patterns=["*.json", "*.safetensors"],
                )
            }
            assert config.model_loading is not None
            config.model_loading.checkpoint_path = checkpoint
            config.model_loading.device = "cpu"
            config.model_loading.dtype = "float32"
            job = config.experiments.accuracy.execution
            assert job is not None
            job.variant = "synthetic_fp32"
            job.protocol_id = "synthetic_accuracy_fixture_v1"
            job.scoring.max_input_tokens = 4  # Exercise left-context truncation.
            assert (
                config.benchmarks is not None and config.benchmarks.accuracy is not None
            )
            config.benchmarks.accuracy.params.baseline_variant = None
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            environment = {
                **os.environ,
                "HF_HOME": str(root / "hf_cache"),
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }
            self.invoke(path, ["experiment_accuracy", "accuracy"], environment)
            output = root / job.output_file
            first = self.read(output)
            assert len(first) == 2 and {row["entry_id"] for row in first} == {"q1"}
            for row in first:
                assert math.isclose(
                    float(row["choice_logprob"]),
                    -math.log(len(vocabulary)),
                    abs_tol=1e-5,
                )
                assert int(row["continuation_token_count"]) == 1
                assert int(row["truncated_context_tokens"]) > 0
                assert int(row["end_process_rss_bytes"]) > 0
                assert (
                    row["start_device"] == "cpu"
                    and row["end_gpu_peak_allocated_bytes"] == ""
                )
            print(
                "One question -> two real forward calls -> two observed CSV rows; uniform-logit oracle passed"
            )
            # Same limit: skip the completed question and process only question two.
            before = output.read_bytes()
            job.record_limit = 1
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            self.invoke(path, ["experiment_accuracy"], environment)
            complete = self.read(output)
            assert len(complete) == 4 and complete[:2] == first
            assert output.read_bytes().startswith(before)
            checkpoint.rename(root / "checkpoint_hidden")
            before = output.read_bytes()
            skipped = self.invoke(path, ["experiment_accuracy"], environment)
            assert "model loading skipped" in skipped.stderr
            assert output.read_bytes() == before
            report = root / "benchmarks/accuracy.csv"
            report.unlink()
            self.invoke(path, ["accuracy"], environment)
            summaries = self.read(report)
            assert len(summaries) == 2 and all(
                row["questions"] == "2" for row in summaries
            )
            print(
                "Resume, all-complete model-load skip, and production benchmark CSV handoff passed"
            )
        print(
            "Temporary random weights, source fixtures, results, and observations removed; not a paper result"
        )

    def resume_check(self, config_path: Path) -> None:
        """Exercise the production CLI twice, using the real saved model and data."""
        config = PipelineRunner.read_config(config_path)
        job = config.experiments.accuracy.execution
        if job is None or job.record_limit != 1:
            raise ValueError("Resume check requires record_limit: 1")
        benchmark = config.benchmarks
        if benchmark is None or benchmark.accuracy is None:
            raise ValueError("Resume check requires the accuracy benchmark config")
        # Keep the caller's model/dataset folders and existing results untouched.
        with tempfile.TemporaryDirectory(prefix="accuracy-pretrained-resume-") as temp:
            root = Path(temp)
            output = root / "calls.csv"
            job.output_file = output
            benchmark.input_path = root
            benchmark.output_path = root
            benchmark.accuracy.input_files = [Path("calls.csv")]
            benchmark.accuracy.output_file = Path("first_report.csv")
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            self.invoke(
                path,
                ["model", "datasets", "experiment_accuracy", "accuracy"],
                os.environ.copy(),
            )
            first = self.read(output)
            columns = job.output_columns
            first_id = first[0][columns.entry_id]
            assert len(first) == int(first[0][columns.choice_count])
            assert {row[columns.entry_id] for row in first} == {first_id}
            before = output.read_bytes()
            offline = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
            continued = self.invoke(path, ["experiment_accuracy"], offline)
            complete = self.read(output)
            added = complete[len(first) :]
            assert output.read_bytes().startswith(before)
            assert added and len(added) == int(added[0][columns.choice_count])
            assert len({row[columns.entry_id] for row in added}) == 1
            assert added[0][columns.entry_id] != first_id
            assert "Question already complete; skipping" in continued.stderr
            assert len({row[columns.call_id] for row in complete}) == len(complete)
            for row in complete:
                assert math.isfinite(float(row[columns.log_probability_sum]))
                assert int(row[columns.scored_tokens]) > 0
                assert row["start_timestamp"] and row["end_timestamp"]
                assert int(row["end_process_rss_bytes"]) > 0
            benchmark.accuracy.output_file = Path("second_report.csv")
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            self.invoke(path, ["accuracy"], offline)
            summaries = self.read(root / "second_report.csv")
            assert summaries and all(row["questions"] == "2" for row in summaries)
            print(
                f"{config.run.model}: production pipeline, offline experiment-only resume, unchanged prior rows, observations, and two-question benchmark passed"
            )

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--tiny", action="store_true")
        mode.add_argument("--config", type=Path)
        parser.add_argument("--resume-check", action="store_true")
        arguments = parser.parse_args()
        if arguments.resume_check:
            if arguments.config is None:
                parser.error("--resume-check requires --config")
            self.resume_check(arguments.config)
            return
        if arguments.tiny:
            self.tiny()
            return
        config = PipelineRunner.read_config(arguments.config)
        job = config.experiments.accuracy.execution
        if job is None or job.record_limit != 1:
            raise ValueError(
                "Real experiment smoke check requires record_limit: 1 in YAML"
            )
        self.invoke(arguments.config, ["experiment_accuracy"], os.environ.copy())
        print(
            "One pending question completed (or all calls already saved); inspect configured CSV"
        )


if __name__ == "__main__":
    RealAccuracyExperimentCheck().run()
