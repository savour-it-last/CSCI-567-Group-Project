"""Offline checks using real saved datasets and the production subset CLI."""

import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from datasets import Dataset, DatasetDict, load_from_disk

from src.datasets.subset import DatasetSubsetSelector, SubsetSelection
from src.pipeline_runner import AccuracyPipelineRunner, PipelineRunner
from src.pipelines.dataset_subset import (
    DatasetSubsetConfig,
    DatasetSubsetPipelineRunner,
    SubsetManifest,
    SubsetTraceColumns,
)


class DatasetSubsetChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = Path(__file__).resolve().parents[1]
        self.config = PipelineRunner.read_config(self.repo / "configs/acquisition.yaml")
        self.config.top_level_path = self.root
        self.config.run.modules = ["dataset_subset"]
        self.names = list(self.config.experiments.accuracy.datasets)
        self.config.dataset_subsets = DatasetSubsetConfig(
            output_path=Path("subsets/first"),
            seed=42,
            columns=SubsetTraceColumns(
                source_index="source_row_index", entry_id="source_entry_id"
            ),
            datasets={
                name: SubsetSelection(
                    split=self.config.experiments.accuracy.datasets[name].split,
                    size=10,
                    stratify_column="subject" if name == "mmlu" else None,
                )
                for name in self.names
            },
        )
        self.rows = [
            {
                "question": f"Question {index}",
                "id": f"question-{index}",
                "choices": ["First", "Second"],
                "answer": index % 2,
                "subject": "A" if index < 12 else "B" if index < 20 else "C",
                # Repeated source IDs must not cause rows to be silently dropped.
                "ind": index % 3,
                "ctx_a": f"Someone performs action {index}.",
                "ctx_b": "Then they",
                "activity_label": "Making tea",
                "endings": ["add water.", "open the door."],
                "label": "0",
                "nested": {"value": str(index)},
            }
            for index in range(24)
        ]
        for name in self.names:
            split = self.config.experiments.accuracy.datasets[name].split
            DatasetDict({split: Dataset.from_list(self.rows)}).save_to_disk(
                str(self.source_path(name))
            )

    def source_path(self, name: str) -> Path:
        return (
            self.root / self.config.paths.datasets / self.config.datasets[name].folder
        )

    def destination(self, name: str, output: str = "first") -> Path:
        return self.root / "subsets" / output / name

    def manifest(self, name: str, output: str = "first") -> SubsetManifest:
        return SubsetManifest.model_validate_json(
            (self.destination(name, output) / "selection.json").read_text()
        )

    def test_cli_exact_rows_stratification_and_source_preservation(self) -> None:
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump(self.config.model_dump(mode="json")))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline_runner",
                "--config",
                str(config_path),
            ],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )
        for name in self.names:
            with self.subTest(dataset=name):
                manifest = self.manifest(name)
                selected = [row.source_index for row in manifest.rows]
                split = manifest.selection.split
                loaded = load_from_disk(str(self.destination(name)))
                assert isinstance(loaded, DatasetDict)
                saved = loaded[split]
                raw_saved = saved.remove_columns(
                    list(manifest.trace_columns.model_dump().values())
                )
                self.assertEqual(len(saved), 10)
                self.assertEqual(len(set(selected)), 10)
                self.assertEqual(selected, sorted(selected))
                self.assertEqual(
                    list(raw_saved), [self.rows[index] for index in selected]
                )
                source = load_from_disk(str(self.source_path(name)))[split]
                self.assertEqual(list(source), self.rows)
                for ordinal, row in enumerate(manifest.rows):
                    self.assertEqual(
                        row.sha256,
                        DatasetSubsetPipelineRunner.row_digest(raw_saved[ordinal]),
                    )
                    self.assertEqual(
                        saved[ordinal]["source_row_index"], row.source_index
                    )
                    self.assertEqual(saved[ordinal]["source_entry_id"], row.entry_id)
                    if name in ("mmlu", "piqa"):
                        self.assertEqual(row.entry_id, str(row.source_index))
                    elif name != "hellaswag":
                        self.assertEqual(row.entry_id, f"question-{row.source_index}")
                self.assertEqual(manifest.random_generator, "random.Random.sample")
                self.assertTrue(manifest.python_version)
                if name == "mmlu":
                    self.assertEqual(
                        Counter(row["subject"] for row in saved),
                        {"A": 5, "B": 3, "C": 2},
                    )
                else:
                    self.assertEqual(
                        selected, sorted(random.Random(42).sample(range(24), 10))
                    )

    def test_seed_reproducibility_reuse_and_changed_settings(self) -> None:
        runner = DatasetSubsetPipelineRunner(self.config)
        runner.run()
        original = self.manifest("mmlu")
        marker = self.destination("mmlu") / "selection.json"
        modified = marker.stat().st_mtime_ns
        with (
            self.assertLogs(level="WARNING"),
            patch.object(DatasetSubsetSelector, "select") as selector,
        ):
            runner.run()
            selector.assert_not_called()
        self.assertEqual(marker.stat().st_mtime_ns, modified)
        settings = self.config.dataset_subsets
        assert settings is not None
        settings.output_path = Path("subsets/second")
        runner.run()
        self.assertEqual(original, self.manifest("mmlu", "second"))
        settings.seed = 43
        with self.assertRaisesRegex(ValueError, "Existing subset differs"):
            runner.run()
        settings.output_path = Path("subsets/third")
        runner.run()
        self.assertNotEqual(original.rows, self.manifest("mmlu", "third").rows)
        self.assertEqual(self.manifest("mmlu"), original)

    def test_invalid_inputs_and_tampered_artifact_fail(self) -> None:
        runner = DatasetSubsetPipelineRunner(self.config)
        settings = self.config.dataset_subsets
        assert settings is not None
        settings.datasets = {"mmlu": settings.datasets["mmlu"]}
        settings.datasets["mmlu"].stratify_column = "missing"
        with self.assertRaisesRegex(ValueError, "Missing configured column"):
            runner.run()
        self.assertFalse(self.destination("mmlu").exists())
        settings.datasets["mmlu"].stratify_column = "subject"
        runner.run()
        marker = self.destination("mmlu") / "selection.json"
        manifest = self.manifest("mmlu")
        manifest.rows[0].sha256 = "changed"
        marker.write_text(manifest.model_dump_json())
        with self.assertRaisesRegex(ValueError, "original source rows"):
            runner.run()
        marker.unlink()
        with self.assertRaises(FileNotFoundError):
            runner.run()

    def test_source_changes_are_rejected(self) -> None:
        runner = DatasetSubsetPipelineRunner(self.config)
        runner.run()
        source = self.config.datasets["arc_easy"]
        source.revision = "different-source-revision"
        with self.assertRaisesRegex(ValueError, "Existing subset differs"):
            runner.run()

    def test_generation_does_not_write_caches_beside_source_data(self) -> None:
        source_root = self.root / self.config.paths.datasets
        before = {
            path.relative_to(source_root): path.read_bytes()
            for path in source_root.rglob("*")
            if path.is_file()
        }
        DatasetSubsetPipelineRunner(self.config).run()
        after = {
            path.relative_to(source_root): path.read_bytes()
            for path in source_root.rglob("*")
            if path.is_file()
        }
        self.assertEqual(before, after)

    def test_failed_write_never_publishes_partial_subset(self) -> None:
        runner = DatasetSubsetPipelineRunner(self.config)
        with (
            patch.object(DatasetDict, "save_to_disk", side_effect=OSError("disk full")),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            runner.run()
        self.assertFalse(self.destination("arc_easy").exists())
        self.assertFalse(list((self.root / "subsets").rglob(".subset-*")))
        runner.run()
        self.assertEqual(len(self.manifest("arc_easy").rows), 10)

    def test_output_cannot_overwrite_sources_or_escape_root(self) -> None:
        settings = self.config.dataset_subsets
        assert settings is not None
        selection = settings.datasets["arc_easy"]
        settings.datasets = {"arc_easy": selection}
        settings.output_path = self.source_path("arc_easy")
        with self.assertRaisesRegex(ValueError, "separate from source"):
            DatasetSubsetPipelineRunner(self.config).run()
        settings.output_path = Path("subsets")
        self.config.datasets["../../escape"] = self.config.datasets["arc_easy"]
        self.config.experiments.accuracy.datasets["../../escape"] = (
            self.config.experiments.accuracy.datasets["arc_easy"]
        )
        settings.datasets = {"../../escape": selection}
        with self.assertRaisesRegex(ValueError, "inside output_path"):
            DatasetSubsetPipelineRunner(self.config).run()

    def test_hellaswag_trace_ids_match_full_pipeline_when_first_occurrence_is_absent(
        self,
    ) -> None:
        settings = self.config.dataset_subsets
        assert settings is not None
        selection = settings.datasets["hellaswag"]
        settings.datasets = {"hellaswag": selection}
        selection.size = 2
        # Both selected rows repeat ind=1; its first occurrence at row 1 is absent.
        with patch.object(DatasetSubsetSelector, "select", return_value=[4, 7]):
            DatasetSubsetPipelineRunner(self.config).run()
        manifest = self.manifest("hellaswag")
        self.assertEqual(
            [row.entry_id for row in manifest.rows], ["1:row:4", "1:row:7"]
        )
        execution = self.config.experiments.accuracy.execution
        assert execution is not None
        execution.dataset = "hellaswag"
        execution.record_limit = None
        source = Dataset.from_list(self.rows)
        # Only enumerate real pipeline entries: no model/observer calls are made.
        runner = AccuracyPipelineRunner(self.config, Mock(), Mock(), Mock())
        entries = list(runner._pending(source, execution, {}, "test-signature"))
        full_ids = list(dict.fromkeys(entry.entry_id for entry in entries))
        self.assertEqual(
            [row.entry_id for row in manifest.rows],
            [full_ids[index] for index in [4, 7]],
        )

    def test_trace_column_names_are_configurable_and_cannot_replace_source_data(
        self,
    ) -> None:
        settings = self.config.dataset_subsets
        assert settings is not None
        settings.datasets = {"mmlu": settings.datasets["mmlu"]}
        settings.columns.entry_id = "original_question_id"
        settings.columns.source_index = "original_position"
        runner = DatasetSubsetPipelineRunner(self.config)
        runner.run()
        loaded = load_from_disk(str(self.destination("mmlu")))
        assert isinstance(loaded, DatasetDict)
        row = loaded["test"][0]
        self.assertEqual(row["original_question_id"], str(row["original_position"]))
        settings.output_path = Path("subsets/collision")
        settings.columns.entry_id = "question"
        with self.assertRaisesRegex(ValueError, "overwrite source columns"):
            runner.run()
        settings.columns.entry_id = settings.columns.source_index
        with self.assertRaisesRegex(ValueError, "distinct nonempty"):
            runner.run()

    def test_modified_trace_columns_are_rejected(self) -> None:
        settings = self.config.dataset_subsets
        assert settings is not None
        settings.datasets = {"mmlu": settings.datasets["mmlu"]}
        runner = DatasetSubsetPipelineRunner(self.config)
        runner.run()
        manifest = self.manifest("mmlu")
        loaded = load_from_disk(str(self.destination("mmlu")))
        assert isinstance(loaded, DatasetDict)
        subset = (
            loaded["test"]
            .remove_columns(settings.columns.entry_id)
            .add_column(settings.columns.entry_id, ["incorrect-id"] * 10)
        )
        tampered = self.root / "tampered"
        DatasetDict({"test": subset}).save_to_disk(str(tampered))
        with self.assertRaisesRegex(ValueError, "original source rows"):
            runner.verify(tampered, Dataset.from_list(self.rows), manifest)

    def test_selector_boundaries_and_exact_proportions(self) -> None:
        for size in (0, -1, 25):
            with self.subTest(size=size), self.assertRaises(ValueError):
                DatasetSubsetSelector.select(24, size, 42)
        with self.assertRaisesRegex(ValueError, "every source row"):
            DatasetSubsetSelector.select(24, 10, 42, ["A"])
        self.assertEqual(DatasetSubsetSelector.select(24, 24, 42), list(range(24)))
        for size in range(1, 25):
            selected = DatasetSubsetSelector.select(
                24, size, 42, [str(row["subject"]) for row in self.rows]
            )
            self.assertEqual(len(set(selected)), size)
            counts = Counter(self.rows[index]["subject"] for index in selected)
            for subject, population in {"A": 12, "B": 8, "C": 4}.items():
                self.assertLess(abs(counts[subject] - size * population / 24), 1)


if __name__ == "__main__":
    unittest.main()
