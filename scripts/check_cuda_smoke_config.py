"""SDK-free checks of node smoke routing; not CUDA execution tests."""

import subprocess
import sys
import unittest
from pathlib import Path

import yaml

from scripts.check_cuda_pipeline_real import CUDASmokeConfig, CUDASmokePipelineRunner


class CUDASmokeConfigChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.path = (
            Path(__file__).resolve().parents[1]
            / "configs/all_quantizers_cuda_smoke.yaml"
        )
        self.config = CUDASmokeConfig(**yaml.safe_load(self.path.read_text()))
        self.runner = CUDASmokePipelineRunner()

    def test_comparison_inputs_follow_configured_producer_paths(self) -> None:
        execution = self.config.experiments.accuracy.execution
        assert execution is not None
        execution.output_file = Path("custom_calls/answers.csv")
        self.runner.validate(self.config)
        jobs = dict(self.runner.comparisons(self.config))
        quality = jobs["quality_inference"]
        assert (
            quality.benchmarks is not None and quality.benchmarks.accuracy is not None
        )
        files = quality.benchmarks.accuracy.input_files
        self.assertEqual(len(files), 14)
        self.assertEqual(len(set(files)), 14)
        self.assertTrue(
            all(path.parts[-2:] == ("custom_calls", "answers.csv") for path in files)
        )
        self.assertEqual(quality.benchmarks.accuracy.params.baseline_variant, "fp16")
        first, second = [
            self.runner.model_config(self.config, name)
            for name in self.config.cuda_smoke.models
        ]
        self.assertEqual(first.paths.full_models, second.paths.full_models)
        self.assertEqual(first.paths.datasets, second.paths.datasets)
        self.assertNotEqual(first.top_level_path, second.top_level_path)

    def test_cost_normalization_never_mixes_weight_widths_or_fp16(self) -> None:
        for name, config in self.runner.comparisons(self.config):
            if not name.startswith("quantization_"):
                continue
            assert config.benchmarks is not None
            score, cost = (
                config.benchmarks.slmq_quant,
                config.benchmarks.quantization_cost,
            )
            assert score is not None and cost is not None
            width = name.removeprefix("quantization_w")
            self.assertEqual(len(score.params.variants), 3)
            self.assertTrue(
                all(f"_w{width}a8" in variant for variant in score.params.variants)
            )
            self.assertEqual(len(cost.input_files), 6)
            self.assertTrue(all("fp16" not in path.parts for path in cost.input_files))
            self.assertEqual(score.params.memory_measure, "cuda_allocator_peak")
            self.assertEqual(score.input_files, [cost.output_file])

    def test_invalid_reference_models_and_memory_source_fail_before_execution(
        self,
    ) -> None:
        self.config.cuda_smoke.models.append(self.config.cuda_smoke.models[0])
        with self.assertRaisesRegex(ValueError, "unique"):
            self.runner.validate(self.config)
        self.config.cuda_smoke.models.pop()
        assert (
            self.config.benchmarks is not None
            and self.config.benchmarks.slmq_infer is not None
        )
        self.config.benchmarks.slmq_infer.params.memory_measure = (
            "max_end_process_rss_proxy"
        )
        with self.assertRaisesRegex(ValueError, "forbids CPU"):
            self.runner.validate(self.config)

    def test_plan_uses_no_torch_or_transformers(self) -> None:
        code = (
            "import sys; from scripts.check_cuda_pipeline_real import CUDASmokePipelineRunner; "
            "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules; "
            f"sys.argv=['smoke','--config',{str(self.path)!r},'--plan']; "
            "CUDASmokePipelineRunner().main()"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=self.path.parents[1],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn('"gpu_execution": "not performed"', result.stdout)


if __name__ == "__main__":
    unittest.main()
