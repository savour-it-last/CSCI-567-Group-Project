"""Exercise real OmniQuant temporary weights on CPU, without downloading models."""

import argparse
import sys
from importlib import import_module
from pathlib import Path


def check(source: Path) -> None:
    sys.path.insert(0, str(source.resolve()))
    torch = import_module("torch")
    quant_linear = import_module("quantize.int_linear").QuantLinear
    for dtype in (torch.float32, torch.float16):
        for with_bias in (False, True):
            original = torch.nn.Linear(4, 3, bias=with_bias, dtype=dtype)
            original.requires_grad_(False)
            layer = quant_linear(
                original,
                weight_quant_params={
                    "n_bits": 8,
                    "symmetric": False,
                    "dynamic_method": "per_channel",
                    "lwc": True,
                },
                act_quant_params={"n_bits": 8, "dynamic_method": "per_token"},
            )
            # This is a no-op for FP32, the path that exposed the parameter alias.
            layer.float()
            if isinstance(layer.weight, torch.nn.Parameter):
                raise AssertionError("Frozen weight buffer retained Parameter type")
            if isinstance(layer.bias, torch.nn.Parameter):
                raise AssertionError("Frozen bias buffer retained Parameter type")
            if "weight" not in dict(layer.named_buffers()):
                raise AssertionError("Canonical weight is not a buffer")
            optimizer = torch.optim.AdamW(layer.parameters(), lr=0.001)
            for _ in range(2):
                optimizer.zero_grad()
                # Same assignments as smooth_and_quant_temporary, including reuse.
                layer.temp_weight = layer.weight
                layer.temp_bias = layer.bias
                layer.temp_weight = layer.weight_quantizer(layer.temp_weight)
                layer.use_temporary_parameter = True
                output = layer(torch.ones(2, 4))
                output.square().mean().backward()
                for name, parameter in layer.named_parameters():
                    if name in {"temp_weight", "temp_bias", "weight", "bias"}:
                        raise AssertionError(f"Unexpected trainable alias: {name}")
                    if (
                        parameter.grad is None
                        or not torch.isfinite(parameter.grad).all()
                    ):
                        raise AssertionError(
                            f"Missing/nonfinite clipping gradient: {name}"
                        )
                optimizer.step()
            del layer.temp_weight, layer.temp_bias
            torch.testing.assert_close(layer.weight, original.weight.float())
            print(f"Passed: {dtype}, bias={with_bias}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/opt/omniquant"))
    args = parser.parse_args()
    check(args.source)


if __name__ == "__main__":
    main()
