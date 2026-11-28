from collections.abc import Callable
from importlib import import_module
from time import perf_counter
from typing import Annotated, Any, cast

from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt

from base import BaseModelRunner, ModelOutput, TokenUsage
from src.models.base import ModelBundle


class ForwardInput(BaseModel):
    token_ids: list[NonNegativeInt]
    batch_size: PositiveInt
    profile: bool
    macs: NonNegativeInt
    use_cache: bool
    synchronize_device: bool
    collect_gpu_peak_memory: bool = True


class ForwardOutput(ModelOutput):
    elapsed_seconds: Annotated[FiniteFloat, Field(gt=0)]
    peak_gpu_memory_bytes: NonNegativeInt | None
    model_parameters: PositiveInt
    macs: PositiveInt
    flops: PositiveInt | None


class ForwardModelRunner(BaseModelRunner):
    """One forward, optionally counted by Calflops; inputs are built before timing."""

    @staticmethod
    def synchronize(torch: Any, device: str, enabled: bool) -> None:
        if enabled:
            if device.split(":")[0] == "cuda":
                torch.cuda.synchronize(device)
            elif device.split(":")[0] == "mps":
                torch.mps.synchronize()

    def run(
        self, model: Any, input_data: Any, token_usage: TokenUsage
    ) -> ForwardOutput:
        if not isinstance(model, ModelBundle) or not isinstance(
            input_data, ForwardInput
        ):
            raise TypeError("Forward runner requires ModelBundle and ForwardInput")
        if model.model.training or not input_data.token_ids:
            raise ValueError(
                "Forward measurement requires eval mode and nonempty tokens"
            )
        torch = import_module("torch")
        inputs = torch.tensor(
            [input_data.token_ids] * input_data.batch_size,
            dtype=torch.long,
            device=model.device,
        )
        kwargs = {
            "input_ids": inputs,
            "attention_mask": torch.ones_like(inputs),
            "use_cache": input_data.use_cache,
            "return_dict": True,
        }
        forward = cast(Callable[..., Any], model.model)
        # Fake-quantized weights are buffers; retain the full model's weight count.
        parameters = (
            model.parameter_count
            if model.parameter_count is not None
            else sum(parameter.numel() for parameter in model.model.parameters())
        )
        self.synchronize(torch, model.device, input_data.synchronize_device)
        flops: int | None = None
        macs = input_data.macs
        with torch.inference_mode():
            started = perf_counter()
            if input_data.profile:
                # Calflops 0.3.2 calls .to(device) on every kwarg. Only pass
                # tensors; set the equivalent HF cache option for this call.
                configuration = cast(Any, model.model).config
                previous_cache = configuration.use_cache
                configuration.use_cache = input_data.use_cache
                try:
                    counted_flops, counted_macs, _ = import_module(
                        "calflops"
                    ).calculate_flops(
                        model=model.model,
                        kwargs={
                            "input_ids": inputs,
                            "attention_mask": kwargs["attention_mask"],
                        },
                        forward_mode="forward",
                        include_backPropagation=False,
                        output_as_string=False,
                        print_results=False,
                        print_detailed=False,
                    )
                finally:
                    configuration.use_cache = previous_cache
                flops, macs = int(counted_flops), int(counted_macs)
            else:
                output = forward(**kwargs)
            self.synchronize(torch, model.device, input_data.synchronize_device)
            elapsed = perf_counter() - started
            # Keep normal forward outputs alive until after synchronization/timing.
            if not input_data.profile:
                del output
        peak = (
            int(torch.cuda.max_memory_allocated(model.device))
            if model.device.split(":")[0] == "cuda"
            and input_data.collect_gpu_peak_memory
            else None
        )
        token_usage.input_tokens += len(input_data.token_ids) * input_data.batch_size
        return ForwardOutput(
            output="",
            token_usage=token_usage,
            elapsed_seconds=elapsed,
            peak_gpu_memory_bytes=peak,
            model_parameters=parameters,
            macs=macs,
            flops=flops,
        )
