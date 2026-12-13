"""Offline checks using real saved datasets and the production subset CLI."""

import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import yaml
from datasets import Dataset, DatasetDict, load_from_disk

from src.datasets.subset import DatasetSubsetSelector, SubsetSelection
from src.pipeline_runner import PipelineRunner
from src.pipelines.dataset_subset import (
    DatasetSubsetConfig,
    DatasetSubsetPipelineRunner,
    SubsetManifest,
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
                "choices": ["First", "Second"],
                "answer": index % 2,
                "subject": "A" if index < 12 else "B" if index < 20 else "C",
                # Repeated source IDs must not cause rows to be silently dropped.
                "ind": index % 3,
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
        split = self.config.experiments.accuracy.datasets[name].split
        return self.root / "subsets" / output / name / split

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
                saved = load_from_disk(str(self.destination(name)))[split]
                self.assertEqual(len(saved), 10)
                self.assertEqual(len(set(selected)), 10)
                self.assertEqual(selected, sorted(selected))
                self.assertEqual(list(saved), [self.rows[index] for index in selected])
                source = load_from_disk(str(self.source_path(name)))[split]
                self.assertEqual(list(source), self.rows)
                for ordinal, row in enumerate(manifest.rows):
                    self.assertEqual(
                        row.sha256,
                        DatasetSubsetPipelineRunner.row_digest(saved[ordinal]),
                    )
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
        selection.split = "../../../../escape"
        with self.assertRaisesRegex(ValueError, "inside output_path"):
            DatasetSubsetPipelineRunner(self.config).run()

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
