import argparse
import csv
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


class RealInferenceExperimentCheck:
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

    def resume_check(self, config: TopLevelConfig) -> None:
        job = config.experiments.inference.execution
        benchmark = config.benchmarks
        if job is None or job.record_limit != 1 or job.measured_iterations != 2:
            raise ValueError(
                "Inference smoke requires record_limit: 1 and measured_iterations: 2"
            )
        if benchmark is None or benchmark.inference is None:
            raise ValueError("Inference benchmark config is required")
        with tempfile.TemporaryDirectory(prefix="inference-resume-") as temp:
            root = Path(temp)
            job.output_file = root / "calls.csv"
            benchmark.input_path = benchmark.output_path = root
            benchmark.inference.input_files = [Path("calls.csv")]
            benchmark.inference.output_file = Path("summary.csv")
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
            self.invoke(path, ["experiment_inference"])
            first = self.read(job.output_file)
            before = job.output_file.read_bytes()
            columns = job.output_columns
            self.invoke(path, ["experiment_inference"])
            complete = self.read(job.output_file)
            assert job.output_file.read_bytes().startswith(before)
            assert len(first) == job.warmup_iterations + 2
            assert len(complete) == 2 * job.warmup_iterations + 3
            assert sum(row[columns.phase] == "profile" for row in complete) == 1
            measured = [row for row in complete if row[columns.phase] == "measured"]
            assert [row[columns.iteration] for row in measured] == ["0", "1"]
            assert columns.session_id is not None
            assert measured[0][columns.session_id] != measured[1][columns.session_id]
            for row in complete:
                assert float(row[columns.elapsed_seconds]) > 0
                assert int(row[columns.macs]) > 0
                assert int(row[columns.model_parameters]) > 0
                assert int(row[columns.model_storage_bytes]) > 0
                assert row["start_timestamp"] and row["end_timestamp"]
                assert int(row["end_process_rss_bytes"]) > 0
            self.invoke(path, ["inference"])
            summary = self.read(root / "summary.csv")
            assert len(summary) == 1 and summary[0]["measured_iterations"] == "2"
            assert summary[0]["complete_run"] == "True"
            skipped = self.invoke(path, ["experiment_inference"])
            assert "model loading skipped" in skipped.stderr
            assert self.read(job.output_file) == complete
            print(
                f"{config.run.model}: real Calflops profile, per-process warmups, two offline measured calls, byte-preserving resume, observation, benchmark, and completed-run skip passed"
            )

    def tiny(self) -> None:
        with tempfile.TemporaryDirectory(prefix="inference-tiny-") as temp:
            root = Path(temp)
            os.environ["HF_HOME"] = str(root / "hf_cache")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_DATASETS_OFFLINE"] = "1"
            checkpoint = root / "checkpoint"
            TinyModelFixture.create(checkpoint)
            datasets = import_module("datasets")
            datasets.DatasetDict(
                {
                    "test": datasets.Dataset.from_list(
                        [{"text": "water stone water stone water stone"}]
                    )
                }
            ).save_to_disk(str(root / "datasets/wikitext2"))
            config = PipelineRunner.read_config(
                Path(__file__).resolve().parents[1] / "configs/acquisition.yaml"
            )
            config.top_level_path = root
            assert config.model_loading is not None
            config.model_loading.checkpoint_path = checkpoint
            config.model_loading.device = "cpu"
            config.model_loading.dtype = "float32"
            job = config.experiments.inference.execution
            assert job is not None
            job.variant = "synthetic_fp32"
            job.sequence_length = 4
            job.warmup_iterations = 1
            job.measured_iterations = 2
            assert (
                config.benchmarks is not None
                and config.benchmarks.inference is not None
            )
            params = config.benchmarks.inference.params
            params.sequence_length = 4
            params.warmup_iterations = 1
            params.measured_iterations = 2
            params.require_gpu_memory = False
            self.resume_check(config)
        print(
            "Temporary tiny-model inference artifacts removed; no GPU measurements invented"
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
    RealInferenceExperimentCheck().run()
