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

from scripts.model_fixture import TinyModelFixture
from src.models.config import TopLevelConfig
from src.pipeline_runner import PipelineRunner


class RealPerplexityExperimentCheck:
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
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return result

    @staticmethod
    def read(path: Path) -> list[dict[str, str]]:
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def resume_check(
        self, config: TopLevelConfig, vocabulary_size: int | None = None
    ) -> None:
        job = config.experiments.perplexity.execution
        benchmark = config.benchmarks
        if job is None or job.record_limit != 1:
            raise ValueError("Perplexity resume check requires record_limit: 1")
        if benchmark is None or benchmark.perplexity is None:
            raise ValueError("Perplexity benchmark config is required")
        with tempfile.TemporaryDirectory(prefix="perplexity-resume-") as temp:
            root = Path(temp)
            job.output_file = root / "calls.csv"
            benchmark.input_path = benchmark.output_path = root
            benchmark.perplexity.input_files = [Path("calls.csv")]
            benchmark.perplexity.output_file = Path("summary.csv")
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            self.invoke(path, ["experiment_perplexity"])
            first = self.read(job.output_file)
            before = job.output_file.read_bytes()
            columns = job.output_columns
            assert len(first) == 1
            self.invoke(path, ["experiment_perplexity"])
            complete = self.read(job.output_file)
            assert len(complete) == 2 and complete[:1] == first
            assert job.output_file.read_bytes().startswith(before)
            assert complete[0][columns.call_id] != complete[1][columns.call_id]
            assert complete[1]["token_start"] == complete[0]["token_end"]
            for row in complete:
                assert math.isfinite(float(row[columns.negative_log_likelihood_sum]))
                assert (
                    int(row[columns.scored_tokens])
                    == int(row["token_end"]) - int(row["token_start"]) - 1
                )
                assert row["start_timestamp"] and row["end_timestamp"]
                assert int(row["end_process_rss_bytes"]) > 0
                if vocabulary_size is not None:
                    assert math.isclose(
                        float(row[columns.negative_log_likelihood_sum]),
                        int(row[columns.scored_tokens]) * math.log(vocabulary_size),
                        abs_tol=1e-5,
                    )
            self.invoke(path, ["perplexity"])
            summary = self.read(root / "summary.csv")
            assert len(summary) == 1 and summary[0]["windows"] == "2"
            if vocabulary_size is not None:
                assert math.isclose(
                    float(summary[0]["perplexity"]), vocabulary_size, abs_tol=1e-5
                )
                loading = config.model_loading
                assert loading is not None and loading.checkpoint_path is not None
                # Keep tokenizer/config available; a complete run must not read weights.
                (loading.checkpoint_path / "model.safetensors").unlink()
                skipped = self.invoke(path, ["experiment_perplexity"])
                assert "model loading skipped" in skipped.stderr
                assert self.read(job.output_file) == complete
            print(
                f"{config.run.model}: two fresh offline experiment-only calls, window resume, unchanged prior bytes, observations, and benchmark handoff passed"
            )

    def tiny(self) -> None:
        with tempfile.TemporaryDirectory(prefix="perplexity-tiny-") as temp:
            root = Path(temp)
            os.environ["HF_HOME"] = str(root / "hf_cache")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            checkpoint = root / "checkpoint"
            vocabulary_size = TinyModelFixture.create(checkpoint)
            datasets = import_module("datasets")
            datasets.DatasetDict(
                {
                    "test": datasets.Dataset.from_list(
                        [{"text": "water stone water stone water stone water stone"}]
                    )
                }
            ).save_to_disk(str(root / "datasets/wikitext2"))
            config = PipelineRunner.read_config(
                Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
            )
            config.top_level_path = root
            config.run.model = "smollm135m"
            assert config.model_loading is not None
            config.model_loading.checkpoint_path = checkpoint
            config.model_loading.device = "cpu"
            config.model_loading.dtype = "float32"
            job = config.experiments.perplexity.execution
            assert job is not None
            job.variant = "synthetic_fp32"
            job.window_tokens = 4
            self.resume_check(config, vocabulary_size)
        print(
            "Real zero-weight Qwen2 oracle PPL=vocabulary size passed; temporary artifacts removed"
        )

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--tiny", action="store_true")
        mode.add_argument("--config", type=Path)
        arguments = parser.parse_args()
        if arguments.tiny:
            self.tiny()
        else:
            self.resume_check(PipelineRunner.read_config(arguments.config))


if __name__ == "__main__":
    RealPerplexityExperimentCheck().run()
