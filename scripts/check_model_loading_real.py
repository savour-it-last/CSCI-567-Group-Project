import argparse
from importlib.metadata import version
from pathlib import Path

from src.models.model_loader import HuggingFaceModelLoader
from src.pipeline_runner import ModelLoadingPipelineRunner, PipelineRunner


class RealModelLoadingCheck:
    """Load existing weights and inspect metadata only; never run a model call."""

    def run(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=Path, required=True)
        arguments = parser.parse_args()
        config = PipelineRunner.read_config(arguments.config)
        bundle = ModelLoadingPipelineRunner(config, HuggingFaceModelLoader()).run()
        parameters = bundle.model.parameters()
        first = next(parameters)
        if str(first.dtype) != f"torch.{bundle.dtype}":
            raise ValueError(f"Loaded dtype differs from config: {first.dtype}")
        actual_device = str(first.device)
        requested_type = bundle.device.split(":")[0]
        if actual_device.split(":")[0] != requested_type:
            raise ValueError(f"Loaded device differs from config: {actual_device}")
        if (
            requested_type == "cuda"
            and ":" in bundle.device
            and actual_device != bundle.device
        ):
            raise ValueError(f"Loaded CUDA index differs from config: {actual_device}")
        count = first.numel() + sum(parameter.numel() for parameter in parameters)
        if bundle.model.training or count <= 0 or bundle.tokenizer.vocab_size <= 0:
            raise ValueError("Expected an evaluation-mode model and nonempty tokenizer")
        print(f"Checkpoint: {bundle.checkpoint_path}")
        print(f"Device: {actual_device}; dtype: {first.dtype}; parameters: {count}")
        print(f"Tokenizer vocabulary: {bundle.tokenizer.vocab_size}")
        print(
            "Versions: "
            + ", ".join(
                f"{name}={version(name)}"
                for name in ("torch", "transformers", "accelerate")
            )
        )
        print("Load-only check passed; no forward pass, generation, or observation")


if __name__ == "__main__":
    RealModelLoadingCheck().run()
