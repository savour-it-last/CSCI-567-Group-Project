"""Check repro configuration and entry points without downloading a model."""

import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from scripts.reproduce_omniquant import OmniQuantReproductionConfig
from scripts.reproduce_spinquant import SpinQuantReproductionConfig
from scripts.reproduction import ReproductionConfig
from src.quantizers.omniquant_cpu import OmniQuantCPUConfig


class ReproductionChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]
        self.values: dict[str, Any] = yaml.safe_load(
            (self.root / "configs/acquisition.yaml").read_text()
        )

    def test_one_yaml_loads_all_three_drivers(self) -> None:
        for config in (
            ReproductionConfig,
            OmniQuantReproductionConfig,
            SpinQuantReproductionConfig,
        ):
            with self.subTest(config=config.__name__):
                self.assertEqual(
                    config(**self.values).reproduction.calibration_records, 1
                )

    def test_paper_symmetry_and_bit_widths_are_checked(self) -> None:
        for field, value in (
            ("weight_bits", 2),
            ("activation_bits", 4),
            ("weight_symmetric", True),
            ("activation_symmetric", False),
            ("alpha", float("nan")),
        ):
            config = yaml.safe_load(
                (self.root / "configs/omniquant_cpu_smoke.yaml").read_text()
            )
            values = config["quantization"]
            values["settings"][field] = value
            with self.subTest(field=field), self.assertRaises(ValidationError):
                OmniQuantCPUConfig(**values)

    def test_smoke_limits_are_positive_and_leave_research_settings_alone(self) -> None:
        config = ReproductionConfig(**self.values)
        assert config.quantization is not None
        self.assertEqual(config.quantization.settings.calibration_max_length, 512)
        self.assertEqual(config.reproduction.calibration_max_length, 32)
        self.values["reproduction"]["calibration_records"] = 0
        with self.assertRaises(ValidationError):
            ReproductionConfig(**self.values)

    def test_help_requires_no_torch_or_upstream_source(self) -> None:
        # Importing an entry point must not load heavyweight SDKs.
        for method in ("smoothquant", "omniquant", "spinquant"):
            class_name = {
                "smoothquant": "SmoothQuantReproduction",
                "omniquant": "OmniQuantReproduction",
                "spinquant": "SpinQuantReproduction",
            }[method]
            code = (
                f"import sys; from scripts.reproduce_{method} import {class_name}; "
                "assert 'torch' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "sys.argv=['repro','--help']; "
                f"{class_name}().main()"
            )
            with self.subTest(method=method):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=self.root,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                self.assertIn("--restore", result.stdout)


if __name__ == "__main__":
    unittest.main()
