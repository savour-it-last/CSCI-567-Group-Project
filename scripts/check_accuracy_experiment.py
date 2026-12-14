import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from datasets import Dataset, DatasetDict
from pydantic import ValidationError

from base import BaseModelRunner, TokenUsage
from src.benchmarks.accuracy import AccuracyInputColumns
from src.datasets.dataset_downloader import DatasetDownloader
from src.experiments.multiple_choice import AccuracyExecutionConfig
from src.model_runners.likelihood import (
    LikelihoodInput,
    LikelihoodModelRunner,
    LikelihoodOutput,
)
from src.models.base import ModelBundle
from src.models.model_downloader import ModelDownloader
from src.observers.environment import EnvironmentObserver, ObservationSettings
from src.pipeline_runner import AccuracyPipelineRunner, PipelineRunner
from src.utils import RowUtils


class ObserverFixture:
    def __init__(self, device: str = "cpu") -> None:
        self.torch = MagicMock()
        self.torch.__version__ = "synthetic"
        self.torch.cuda.memory_allocated.return_value = 128
        self.torch.cuda.memory_reserved.return_value = 256
        self.torch.cuda.max_memory_allocated.return_value = 512
        self.torch.mps.current_allocated_memory.return_value = 128
        self.torch.mps.driver_allocated_memory.return_value = 256
        process = MagicMock()
        process.memory_info.return_value = SimpleNamespace(rss=100, vms=200)
        process.cpu_times.return_value = SimpleNamespace(user=1.0, system=0.5)
        process.cpu_percent.return_value = 2.5
        process.num_threads.return_value = 2
        psutil = MagicMock()
        psutil.Process.return_value = process
        with patch(
            "src.observers.environment.import_module",
            side_effect={"torch": self.torch, "psutil": psutil}.__getitem__,
        ):
            self.observer = EnvironmentObserver(
                device,
                ObservationSettings(
                    synchronize_device=True, reset_cuda_peak_memory=True
                ),
            )


class ScoringFixture(BaseModelRunner):
    def __init__(
        self, path: Path, fail_on: int | None = None, verify_live: bool = False
    ) -> None:
        self.path = path
        self.fail_on = fail_on
        self.verify_live = verify_live
        self.calls: list[LikelihoodInput] = []

    def run(
        self, model: Any, input_data: Any, token_usage: TokenUsage
    ) -> LikelihoodOutput:
        if not isinstance(input_data, LikelihoodInput):
            raise TypeError("Expected LikelihoodInput")
        self.calls.append(input_data)
        if self.verify_live:
            with self.path.open(newline="") as stream:
                assert len(list(csv.DictReader(stream))) == len(self.calls) - 1
        if self.fail_on == len(self.calls):
            raise RuntimeError("synthetic scoring failure")
        token_usage.input_tokens = 5
        return LikelihoodOutput(
            output=input_data.continuation,
            token_usage=token_usage,
            log_probability_sum=-float(len(input_data.continuation)),
            scored_tokens=1,
            input_tokens=5,
            context_tokens=5,
            truncated_context_tokens=0,
            is_greedy=False,
        )


class AccuracyExperimentChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        repository = Path(__file__).resolve().parents[1]
        self.config = PipelineRunner.read_config(
            repository / "configs/acquisition.yaml"
        )
        self.config.top_level_path = self.root
        job = self.config.experiments.accuracy.execution
        assert job is not None
        self.job = job
        self.path = self.root / job.output_file
        self.rows: list[dict[str, object]] = [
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
        self.save_dataset(self.rows)
        model = MagicMock()
        model.training = False
        self.bundle = ModelBundle(
            model, MagicMock(), self.root, self.root, "cpu", "float16"
        )
        self.datasets = PipelineRunner(
            self.config, ModelDownloader(), DatasetDownloader()
        )

    def save_dataset(
        self, rows: list[dict[str, object]], folder: str = "arc_easy"
    ) -> None:
        DatasetDict({"test": Dataset.from_list(rows)}).save_to_disk(
            str(self.root / "datasets" / folder)
        )
        self.config.datasets["arc_easy"].folder = Path(folder)

    def saved(self) -> list[dict[str, str]]:
        with self.path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def run_pipeline(
        self,
        scoring: ScoringFixture,
        observer: ObserverFixture | None = None,
        load: bool = False,
    ) -> None:
        selected = observer if observer is not None else ObserverFixture()
        AccuracyPipelineRunner(
            self.config, self.datasets, scoring, selected.observer
        ).run(None if load else self.bundle)

    def test_single_question_live_write_observation_and_real_benchmark(self) -> None:
        scoring = ScoringFixture(self.path, verify_live=True)
        observer = ObserverFixture()
        self.run_pipeline(scoring, observer)
        rows = self.saved()
        self.assertEqual(
            [row["call_id"] for row in rows], ["q1:choice:0", "q1:choice:1"]
        )
        self.assertEqual(rows[0]["context"], "Question: Which is liquid?\nAnswer:")
        self.assertEqual(rows[0]["continuation"], " water")
        self.assertEqual(rows[0]["choice_character_count"], "5")
        self.assertEqual(rows[0]["start_device"], "cpu")
        self.assertEqual(rows[0]["end_process_rss_bytes"], "100")
        self.assertEqual(rows[0]["end_gpu_peak_allocated_bytes"], "")
        self.assertTrue(rows[0]["start_timestamp"] and rows[0]["end_timestamp"])
        self.assertIsNone(observer.observer.started)
        observer.torch.cuda.memory_allocated.assert_not_called()
        path = self.root / "config.yaml"
        import yaml

        path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(path),
                "--modules",
                "accuracy",
            ],
            check=True,
            capture_output=True,
        )
        with (self.root / "benchmarks/accuracy.csv").open(newline="") as stream:
            report = list(csv.DictReader(stream))
        self.assertEqual(len(report), 2)
        self.assertEqual(report[0]["questions"], "1")

    def test_resume_partial_question_then_advance_without_counting_completed(
        self,
    ) -> None:
        observer = ObserverFixture()
        failed = ScoringFixture(self.path, fail_on=2)
        with self.assertRaisesRegex(RuntimeError, "synthetic scoring failure"):
            self.run_pipeline(failed, observer)
        self.assertEqual(len(self.saved()), 1)
        self.assertIsNone(observer.observer.started)
        resumed = ScoringFixture(self.path)
        self.run_pipeline(resumed)
        self.assertEqual(len(resumed.calls), 1)
        self.assertEqual(len(self.saved()), 2)
        next_question = ScoringFixture(self.path)
        self.run_pipeline(next_question)
        self.assertEqual(len(next_question.calls), 2)
        self.assertEqual({row["entry_id"] for row in self.saved()}, {"q1", "q2"})
        finished = ScoringFixture(self.path)
        with patch(
            "src.pipeline_runner.HuggingFaceModelLoader.load",
            side_effect=AssertionError("must not load completed run"),
        ):
            self.run_pipeline(finished, load=True)
        self.assertEqual(finished.calls, [])

    def test_arc_challenge_uses_selected_dataset_and_same_call_contract(self) -> None:
        DatasetDict({"test": Dataset.from_list(self.rows)}).save_to_disk(
            str(self.root / "datasets/arc_challenge")
        )
        self.job.dataset = "arc_challenge"
        self.run_pipeline(ScoringFixture(self.path))
        rows = self.saved()
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["dataset"] for row in rows}, {"arc_challenge"})
        self.assertEqual(rows[0]["context"], "Question: Which is liquid?\nAnswer:")

    def test_piqa_two_source_columns_and_numeric_reference(self) -> None:
        rows = [
            {
                "goal": "Keep a drink cold",
                "sol1": "Use ice",
                "sol2": "Use a heater",
                "label": 0,
            }
        ]
        DatasetDict({"validation": Dataset.from_list(rows)}).save_to_disk(
            str(self.root / "datasets/piqa")
        )
        self.job.dataset = "piqa"
        self.run_pipeline(ScoringFixture(self.path))
        saved = self.saved()
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[0]["context"], "Question: Keep a drink cold\nAnswer:")
        self.assertEqual(saved[0]["continuation"], " Use ice")
        self.assertEqual(saved[1]["continuation"], " Use a heater")
        self.assertEqual(saved[0]["entry_id"], "0")
        self.assertEqual(saved[0]["reference_choice"], "0")

    def test_mmlu_prompt_displays_labels_but_scores_full_choice_text(self) -> None:
        rows = [
            {
                "question": "What is two plus two?",
                "choices": ["one", "two", "three", "four"],
                "answer": 3,
                "subject": "elementary_mathematics",
            }
        ]
        DatasetDict({"test": Dataset.from_list(rows)}).save_to_disk(
            str(self.root / "datasets/mmlu")
        )
        self.job.dataset = "mmlu"
        self.run_pipeline(ScoringFixture(self.path))
        saved = self.saved()
        self.assertEqual(len(saved), 4)
        self.assertEqual(
            saved[0]["context"],
            "Question: What is two plus two?\nChoices:\nA. one\nB. two\nC. three\nD. four\nAnswer:",
        )
        self.assertEqual(saved[-1]["continuation"], " four")
        self.assertEqual(saved[-1]["reference_choice"], "3")
        self.assertEqual(saved[-1]["category"], "elementary_mathematics")
        prompt = self.config.experiments.accuracy.datasets["mmlu"].prompt
        assert prompt is not None
        prompt.display_labels = ["A", "B"]
        with self.assertRaisesRegex(ValueError, "settings or dataset differ"):
            self.run_pipeline(ScoringFixture(self.path))
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "display labels"):
            self.run_pipeline(ScoringFixture(self.path))
        self.assertFalse(self.path.exists())

    def test_hellaswag_context_and_cleanup_follow_upstream_order(self) -> None:
        rows = [
            {
                "ctx_a": "someone [title] pours [noise] water.",
                "ctx_b": "THEN STIRS",
                "activity_label": "Making tea",
                "endings": ["  Adds [junk] sugar.  ", "[title] Opens  door."],
                "label": "0",
                "ind": 42,
            }
        ]
        DatasetDict({"validation": Dataset.from_list(rows)}).save_to_disk(
            str(self.root / "datasets/hellaswag")
        )
        self.job.dataset = "hellaswag"
        self.run_pipeline(ScoringFixture(self.path))
        saved = self.saved()
        self.assertEqual(len(saved), 2)
        self.assertEqual(
            saved[0]["context"], "Making tea: someone. pours water. Then stirs"
        )
        self.assertEqual(saved[0]["continuation"], " Adds sugar.")
        # Upstream strips BEFORE removing brackets, leaving a leading space.
        self.assertEqual(saved[1]["continuation"], "  Opens door.")
        self.assertEqual(saved[1]["choice_character_count"], str(len(" Opens door.")))
        self.assertEqual(saved[0]["entry_id"], "42")
        self.assertEqual(saved[0]["category"], "Making tea")
        self.path.unlink()
        self.config.experiments.accuracy.datasets[
            "hellaswag"
        ].columns.context_end = None
        with self.assertRaisesRegex(ValueError, "context_end and activity"):
            self.run_pipeline(ScoringFixture(self.path))
        self.assertFalse(self.path.exists())

    def test_hellaswag_repeated_source_ids_resume_without_losing_questions(
        self,
    ) -> None:
        rows = [
            {
                "ctx_a": f"Someone performs action {index}.",
                "ctx_b": "Then they",
                "activity_label": "Making tea",
                "endings": ["add water.", "open the door."],
                "label": "0",
                "ind": 180,
            }
            for index in range(3)
        ]
        DatasetDict({"validation": Dataset.from_list(rows)}).save_to_disk(
            str(self.root / "datasets/hellaswag")
        )
        self.job.dataset = "hellaswag"
        # This prefix has the same IDs/signature as a legacy partial run.
        self.run_pipeline(ScoringFixture(self.path))
        prefix = self.path.read_bytes()
        self.assertEqual(self.saved()[0]["entry_id"], "180")
        self.job.record_limit = None
        with self.assertRaisesRegex(RuntimeError, "synthetic scoring failure"):
            self.run_pipeline(ScoringFixture(self.path, fail_on=2))
        self.assertTrue(self.path.read_bytes().startswith(prefix))
        resumed = ScoringFixture(self.path)
        self.run_pipeline(resumed)
        self.assertEqual(len(resumed.calls), 3)
        saved = self.saved()
        self.assertEqual(len(saved), 6)
        self.assertEqual(len({row["call_id"] for row in saved}), 6)
        self.assertEqual(
            [row["entry_id"] for row in saved[::2]],
            ["180", "180:row:1", "180:row:2"],
        )
        finished = ScoringFixture(self.path)
        self.run_pipeline(finished)
        self.assertEqual(finished.calls, [])

    def test_duplicate_source_ids_still_fail_for_other_datasets(self) -> None:
        self.rows[1]["id"] = "q1"
        self.save_dataset(self.rows, "duplicate_ids")
        self.job.record_limit = None
        with self.assertRaisesRegex(ValueError, "Duplicate source question ID: q1"):
            self.run_pipeline(ScoringFixture(self.path))

    def test_omitted_limit_means_all_pending_and_zero_is_invalid(self) -> None:
        fields = self.job.model_dump()
        fields.pop("record_limit")
        self.config.experiments.accuracy.execution = AccuracyExecutionConfig(**fields)
        scoring = ScoringFixture(self.path)
        self.run_pipeline(scoring)
        self.assertEqual(len(scoring.calls), 4)
        with self.assertRaises(ValidationError):
            AccuracyExecutionConfig.model_validate({**fields, "record_limit": 0})

    def test_changed_settings_dataset_and_duplicate_saved_rows_raise(self) -> None:
        self.run_pipeline(ScoringFixture(self.path))
        self.job.scoring.use_cache = True
        scoring = ScoringFixture(self.path)
        with self.assertRaisesRegex(ValueError, "settings or dataset differ"):
            self.run_pipeline(scoring)
        self.assertEqual(scoring.calls, [])
        self.job.scoring.use_cache = False
        self.save_dataset(
            self.rows
            + [
                {
                    "id": "q3",
                    "question": "New question",
                    "choices": {"text": ["yes", "no"], "label": ["A", "B"]},
                    "answerKey": "A",
                }
            ],
            "changed",
        )
        with self.assertRaisesRegex(ValueError, "settings or dataset differ"):
            self.run_pipeline(scoring)
        self.config.datasets["arc_easy"].folder = Path("arc_easy")
        rows = self.saved()
        with self.path.open("a", newline="") as stream:
            csv.DictWriter(stream, fieldnames=list(rows[0])).writerow(rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate saved call"):
            self.run_pipeline(scoring)

    def test_invalid_csv_tail_and_reordered_header_raise_before_calls(self) -> None:
        self.run_pipeline(ScoringFixture(self.path))
        original = self.path.read_bytes()
        self.path.write_bytes(original[:-1])
        scoring = ScoringFixture(self.path)
        with self.assertRaisesRegex(ValueError, "incomplete tail"):
            self.run_pipeline(scoring)
        self.assertEqual(scoring.calls, [])
        self.path.write_bytes(original)
        rows = self.saved()
        # Appending in a different header order would corrupt an existing CSV.
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(reversed(rows[0])))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "schema differs"):
            self.run_pipeline(scoring)
        self.assertEqual(scoring.calls, [])

    def test_column_mappings_are_used_for_source_and_output(self) -> None:
        renamed: list[dict[str, object]] = [
            {
                "qid": row["id"],
                "stem": row["question"],
                "answers": {
                    "words": RowUtils.read_column(row, "choices.text"),
                    "letters": RowUtils.read_column(row, "choices.label"),
                },
                "correct": row["answerKey"],
                "subject": "science",
            }
            for row in self.rows
        ]
        self.save_dataset(renamed, "renamed")
        columns = self.config.experiments.accuracy.datasets["arc_easy"].columns
        columns.question = "stem"
        columns.choices = ["answers.words"]
        columns.answer = "correct"
        columns.choice_labels = "answers.letters"
        columns.entry_id = "qid"
        columns.category = "subject"
        self.job.output_columns = AccuracyInputColumns(
            **{
                role: f"stored_{column}"
                for role, column in self.job.output_columns.model_dump().items()
            }
        )
        self.run_pipeline(ScoringFixture(self.path))
        self.assertEqual(self.saved()[0]["stored_entry_id"], "q1")
        self.assertEqual(self.saved()[0]["stored_category"], "science")
        self.assertIn("stored_choice_logprob", self.saved()[0])

    def test_invalid_input_is_rejected_before_calls_and_no_overwrite(self) -> None:
        columns = self.config.experiments.accuracy.datasets["arc_easy"].columns
        columns.question = "missing"
        scoring = ScoringFixture(self.path)
        with self.assertRaisesRegex(ValueError, "Missing configured column"):
            self.run_pipeline(scoring)
        self.assertEqual(scoring.calls, [])
        self.assertFalse(self.path.exists())
        columns.question = "question"
        self.run_pipeline(scoring)
        before = self.path.read_bytes()
        self.job.skip_completed_calls = False
        with self.assertRaises(FileExistsError):
            self.run_pipeline(scoring)
        self.assertEqual(before, self.path.read_bytes())

    def test_tokenization_options_and_overflow_checks(self) -> None:
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = self.encode_fixture
        bundle = ModelBundle(
            self.bundle.model, tokenizer, self.root, self.root, "cpu", "float16"
        )
        request = LikelihoodInput(
            context="ctx", continuation=" target", settings=self.job.scoring
        )
        self.assertEqual(
            LikelihoodModelRunner.encode(bundle, request), ([1, 2], [3, 4])
        )
        request.settings.tokenization = "joint"
        self.assertEqual(
            LikelihoodModelRunner.encode(bundle, request), ([1, 2], [3, 4])
        )
        request.settings.max_input_tokens = 2
        request.settings.overflow = "error"
        with self.assertRaisesRegex(ValueError, "input exceeds"):
            LikelihoodModelRunner().score(bundle, request, TokenUsage())
        request.settings.max_input_tokens = 1
        with self.assertRaisesRegex(ValueError, "Continuation exceeds"):
            LikelihoodModelRunner.encode(bundle, request)

    @staticmethod
    def encode_fixture(text: str, *, add_special_tokens: bool) -> list[int]:
        return {"ctx": [1, 2], " target": [3, 4], "ctx target": [1, 2, 3, 4]}[text]

    def test_observer_device_capabilities_do_not_fabricate_gpu_metrics(self) -> None:
        for device in ["cpu", "mps", "cuda:0"]:
            fixture = ObserverFixture(device)
            fixture.observer.start()
            values = list(fixture.observer.stop().values())
            self.assertEqual(len(values), 2)
            end = values[-1].model_dump()
            if device == "cpu":
                self.assertIsNone(end["gpu_allocated_bytes"])
            elif device == "mps":
                self.assertEqual(end["gpu_driver_allocated_bytes"], 256)
                self.assertIsNone(end["gpu_peak_allocated_bytes"])
            else:
                self.assertEqual(end["gpu_peak_allocated_bytes"], 512)
                self.assertEqual(end["cuda_peak_scope"], "call")
                fixture.torch.cuda.reset_peak_memory_stats.assert_called_once_with(
                    device
                )
            self.assertIsNone(end["gpu_usage"])


if __name__ == "__main__":
    unittest.main()
