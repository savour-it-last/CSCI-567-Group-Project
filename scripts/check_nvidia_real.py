"""Real NVIDIA preflight to run on the node before the full pipeline smoke."""

import argparse
import json
import subprocess
from importlib import import_module
from pathlib import Path
from typing import Any

from src.models.config import TopLevelConfig
from src.pipeline_runner import PipelineRunner
from src.quantizers.smoothquant import SmoothQuantSource


class NvidiaSmokeCheck:
    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        print(json.dumps(self.check(config), indent=2))

    @staticmethod
    def check(config: TopLevelConfig) -> dict[str, Any]:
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
        # Availability checks do not initialize the CUDA allocator.
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            left = torch.ones(
                (size, size), device=device, dtype=getattr(torch, loading.dtype)
            )
            result = left @ left
            torch.cuda.synchronize(device)
            torch.testing.assert_close(result, torch.full_like(result, size))
        # Exercise the compiled SpinQuant operator and its backward kernel too.
        # Ones transform to [size, 0, ...]; this exact oracle needs no CPU fallback.
        if size & (size - 1):
            raise ValueError(
                "CUDA Hadamard preflight requires power-of-two sequence_length"
            )
        hadamard = import_module("fast_hadamard_transform").hadamard_transform
        inputs = torch.ones(
            (2, size), device=device, dtype=torch.float32, requires_grad=True
        )
        transformed = hadamard(inputs)
        expected = torch.zeros_like(inputs)
        expected[:, 0] = size
        torch.testing.assert_close(transformed, expected)
        transformed.sum().backward()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(inputs.grad, expected)
        if transformed.device.type != "cuda":
            raise AssertionError("Hadamard operator did not execute on CUDA")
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
            "hadamard_forward_backward": "passed",
            "scope": "driver access, CUDA matmul/Hadamard kernels and allocator; run the full pipeline next",
        }
        return report


if __name__ == "__main__":
    NvidiaSmokeCheck().run()
