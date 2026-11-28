import unittest
from pathlib import Path

from pydantic import ValidationError

from src.models.config import MatrixSettings, QuantizationCase
from src.pipeline_runner import PipelineRunner
from src.pipelines.matrix import QuantizationMatrixPipelineRunner


class QuantizationMatrixChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1] / "configs/spinquant_cpu_smoke.yaml"
        )
        self.case = QuantizationCase(
            variant="spinquant_w8a8", quantization=self.config.quantization
        )
        self.config.run.matrix = MatrixSettings(
            output_path=Path("runs"), cases=[self.case]
        )
        self.pipeline = QuantizationMatrixPipelineRunner(self.config)

    def test_cases_share_inputs_but_have_independent_native_and_csv_paths(self) -> None:
        case = self.pipeline.case_config(self.case)
        self.assertIsNone(case.run.matrix)
        self.assertEqual(case.paths, self.config.paths)
        self.assertEqual(case.models, self.config.models)
        self.assertEqual(case.datasets, self.config.datasets)
        self.assertNotIn("model", case.run.modules or [])
        self.assertNotIn("datasets", case.run.modules or [])
        assert case.model_loading is not None
        self.assertEqual(
            case.model_loading.quantized_path,
            Path("runs/spinquant_w8a8/checkpoints/repetition_0/checkpoint"),
        )
        assert case.experiments.accuracy.execution is not None
        self.assertEqual(
            case.experiments.accuracy.execution.output_file,
            Path("runs/spinquant_w8a8/experiments/accuracy.csv"),
        )
        assert self.config.experiments.accuracy.execution is not None
        self.assertEqual(
            self.config.experiments.accuracy.execution.output_file,
            Path("experiments/accuracy.csv"),
        )
        self.assertIsNot(case.quantization, self.case.quantization)

    def test_full_model_case_skips_only_quantization_stages(self) -> None:
        case = self.pipeline.case_config(
            QuantizationCase(variant="fp16", quantization=None)
        )
        self.assertIsNone(case.quantization)
        assert case.model_loading is not None
        self.assertIsNone(case.model_loading.quantized_path)
        self.assertNotIn("quantize", case.run.modules or [])
        self.assertNotIn("experiment_quantization_cost", case.run.modules or [])
        self.assertIn("experiment_accuracy", case.run.modules or [])

    def test_duplicate_variants_and_unsafe_names_fail_before_execution(self) -> None:
        assert self.config.run.matrix is not None
        self.config.run.matrix.cases.append(self.case)
        with self.assertRaisesRegex(ValueError, "unique"):
            QuantizationMatrixPipelineRunner(self.config)
        with self.assertRaises(ValidationError):
            QuantizationCase(variant="../inputs", quantization=None)

    def test_absolute_output_paths_cannot_accidentally_pool_case_results(self) -> None:
        assert self.config.benchmarks is not None
        self.config.benchmarks.output_path = Path("/absolute/shared")
        with self.assertRaisesRegex(ValueError, "relative"):
            self.pipeline.case_config(self.case)


if __name__ == "__main__":
    unittest.main()
