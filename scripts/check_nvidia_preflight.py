"""CPU-only regression for CUDA allocator initialization before preflight reset."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.check_nvidia_real import NvidiaSmokeCheck
from src.pipeline_runner import PipelineRunner


class NvidiaPreflightChecks(unittest.TestCase):
    def test_initializes_allocator_before_resetting_peak_stats(self) -> None:
        config = PipelineRunner.read_config(
            Path(__file__).resolve().parents[1]
            / "configs/all_quantizers_cuda_smoke.yaml"
        )
        torch = Mock()
        initialized = False

        def initialize() -> None:
            nonlocal initialized
            initialized = True

        def reset(device: object) -> None:
            if not initialized:
                raise RuntimeError("Invalid device argument")

        torch.cuda.init.side_effect = initialize
        torch.cuda.reset_peak_memory_stats.side_effect = reset
        # Stop after the allocator boundary; this test claims no GPU execution.
        torch.inference_mode.side_effect = RuntimeError("kernel boundary reached")
        with (
            patch("scripts.check_nvidia_real.import_module", return_value=torch),
            patch("scripts.check_nvidia_real.SmoothQuantSource.validate"),
            patch("scripts.check_nvidia_real.subprocess.run"),
            self.assertRaisesRegex(RuntimeError, "kernel boundary reached"),
        ):
            NvidiaSmokeCheck.check(config)
        torch.cuda.set_device.assert_called_once_with(torch.device.return_value)
        torch.cuda.reset_peak_memory_stats.assert_called_once_with(
            torch.device.return_value
        )


if __name__ == "__main__":
    unittest.main()
