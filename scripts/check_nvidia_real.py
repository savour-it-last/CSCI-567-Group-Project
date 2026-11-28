"""Real NVIDIA preflight to run on the node before the full pipeline smoke."""

import argparse
import json
import subprocess
from importlib import import_module
from pathlib import Path
from typing import Any

from src.pipeline_runner import PipelineRunner
from src.quantizers.smoothquant import SmoothQuantSource


class NvidiaSmokeCheck:
    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        loading = config.model_loading
        inference = config.experiments.inference.execution
        if loading is None or inference is None:
            raise ValueError("Configure model_loading and inference execution")
        if loading.device.split(":")[0] != "cuda":
            raise ValueError("NVIDIA smoke requires model_loading.device: cuda:0")
        torch = import_module("torch")
        if not torch.cuda.is_available():
            raise RuntimeError("No accessible NVIDIA CUDA device")
        SmoothQuantSource.validate()
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # Use the configured inference size/dtype; run a real device kernel.
        size = inference.sequence_length
        device = torch.device(loading.device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            left = torch.ones(
                (size, size), device=device, dtype=getattr(torch, loading.dtype)
            )
            result = left @ left
            torch.cuda.synchronize(device)
            torch.testing.assert_close(result, torch.full_like(result, size))
        peak = int(torch.cuda.max_memory_allocated(device))
        if result.device.type != "cuda" or peak <= 0:
            raise AssertionError("CUDA kernel or allocator measurement failed")
        report: dict[str, Any] = {
            "status": "passed",
            "torch": str(torch.__version__),
            "compiled_cuda": torch.version.cuda,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device),
            "compute_capability": torch.cuda.get_device_capability(device),
            "peak_allocated_bytes": peak,
            "nvidia_smi": smi.stdout.strip(),
            "scope": "driver access, CUDA kernel and allocator; run the full pipeline next",
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    NvidiaSmokeCheck().run()
