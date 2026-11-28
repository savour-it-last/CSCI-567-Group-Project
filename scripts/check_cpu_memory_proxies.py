"""CPU proxy semantics: sampled RSS is separate from actual CUDA peaks."""

import unittest

import scripts.check_inference as inference_checks
import scripts.check_quantization_cost as cost_checks
import scripts.check_slmq_infer as infer_score_checks
import scripts.check_slmq_quant as quant_score_checks
from src.benchmarks.inference import InferenceBenchmark, InferenceInput
from src.benchmarks.quantization_cost import (
    QuantizationCostBenchmark,
    QuantizationCostInput,
)
from src.benchmarks.slmq_infer import InferenceScoreBenchmark, InferenceScoreInput
from src.benchmarks.slmq_quant import QuantizationScoreBenchmark, QuantizationScoreInput
from src.models.benchmark import ProcessRSSRecord


class CPUMemoryProxyChecks(unittest.TestCase):
    def test_inference_rss_uses_measured_endpoints_and_preserves_gpu_peak(self) -> None:
        fixture = inference_checks.InferenceChecks()
        records = fixture.records()
        rss = [
            ProcessRSSRecord(**row.model_dump(), process_rss_bytes=index + 100)
            for index, row in enumerate(records)
        ]
        result = InferenceBenchmark().calculate(
            InferenceInput(
                config=fixture.config(), records=records, process_rss_records=rss
            )
        )
        for row in result:
            expected = max(
                sample.process_rss_bytes
                for sample, call in zip(rss, records, strict=True)
                if sample.key() == row.key() and call.phase == "measured"
            )
            self.assertEqual(row.max_end_process_rss_bytes, expected)
            self.assertIsNotNone(row.peak_gpu_memory_bytes)

    def test_missing_duplicate_and_unmatched_rss_calls_raise(self) -> None:
        fixture = inference_checks.InferenceChecks()
        records = fixture.records()
        rss = [
            ProcessRSSRecord(**row.model_dump(), process_rss_bytes=100)
            for row in records
        ]
        wrong = rss[0].model_copy(update={"call_id": "unmatched"})
        for bad in (rss[:-1], rss + rss[:1], [wrong, *rss[1:]]):
            with self.assertRaises(ValueError):
                InferenceBenchmark().calculate(
                    InferenceInput(
                        config=fixture.config(),
                        records=records,
                        process_rss_records=bad,
                    )
                )

    def test_quantization_rss_covers_repetitions_without_replacing_gpu_peak(
        self,
    ) -> None:
        fixture = cost_checks.QuantizationCostChecks()
        records = fixture.records()
        rss = [
            ProcessRSSRecord(**row.model_dump(), process_rss_bytes=index + 100)
            for index, row in enumerate(records)
        ]
        result = QuantizationCostBenchmark().calculate(
            QuantizationCostInput(
                config=fixture.config(), records=records, process_rss_records=rss
            )
        )
        for row in result:
            self.assertEqual(
                row.max_end_process_rss_bytes,
                max(
                    sample.process_rss_bytes
                    for sample in rss
                    if sample.key() == row.key()
                ),
            )
            self.assertIsNotNone(row.peak_gpu_memory_bytes)

    def test_inference_proxy_score_is_explicitly_labelled(self) -> None:
        fixture = infer_score_checks.InferenceScoreChecks()
        config = fixture.config()
        gpu = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=fixture.records())
        )[0]
        self.assertEqual(
            (gpu.score_name, gpu.memory_measure), ("slmq_infer", "cuda_allocator_peak")
        )
        config.params.memory_measure = "max_end_process_rss_proxy"
        result = InferenceScoreBenchmark().calculate(
            InferenceScoreInput(config=config, records=fixture.records())
        )[0]
        self.assertEqual(result.score_name, "slmq_infer_cpu_proxy")
        self.assertEqual(result.memory_measure, config.params.memory_measure)
        self.assertEqual(result.score, gpu.score)

    def test_quantization_proxy_score_is_explicitly_labelled(self) -> None:
        fixture = quant_score_checks.QuantizationScoreChecks()
        config = fixture.config()
        config.params.memory_measure = "max_end_process_rss_proxy"
        results = QuantizationScoreBenchmark().calculate(
            QuantizationScoreInput(config=config, records=fixture.records())
        )
        self.assertTrue(
            all(
                row.score_name == "slmq_quant_cpu_proxy"
                and row.memory_measure == config.params.memory_measure
                for row in results
            )
        )


if __name__ == "__main__":
    unittest.main()
