"""Standalone calibration prototype; not registered in the production pipeline."""

import copy
import importlib.metadata
import json
import logging
import random
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from datasets import load_from_disk

from src.models.model_loader import HuggingFaceModelLoader, ModelLoadingConfig

torch = import_module("torch")
transformers = import_module("transformers")


class ScaleHook:
    def __init__(self, name: str, scales: dict[str, Any]) -> None:
        self.name, self.scales = name, scales

    def __call__(self, module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        current = (
            inputs[0]
            .detach()
            .reshape(-1, inputs[0].shape[-1])
            .abs()
            .amax(dim=0)
            .float()
            .cpu()
        )
        previous = self.scales.get(self.name)
        self.scales[self.name] = (
            current if previous is None else torch.maximum(previous, current)
        )


class OmniQuantSmoke:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.root = Path(config["root"]).resolve()
        self.source = Path(config.get("source_path") or self.root / "OmniQuant")
        self.checkpoint = Path(
            config.get("checkpoint_path") or self.root / "models/smollm135m"
        )
        self.dataset = Path(
            config.get("dataset_path") or self.root / "datasets/wikitext2"
        )
        self.artifact = self.root / "artifacts/omniquant"
        self.device = torch.device(config["device"])
        self.dtype = getattr(torch, config["dtype"])

    def environment(self) -> None:
        expected = self.config["environment"]
        actual_python = ".".join(map(str, sys.version_info[:3]))
        if actual_python != expected["python"]:
            raise RuntimeError(
                f"Expected Python {expected['python']}; got {actual_python}"
            )
        if torch.__version__.split("+")[0] != expected["torch"]:
            raise RuntimeError(f"Wrong Torch version: {torch.__version__}")
        for package in ("transformers", "datasets", "accelerate"):
            if importlib.metadata.version(package) != expected[package]:
                raise RuntimeError(f"Wrong {package} version")
        if self.device.type == "cuda":
            if not torch.cuda.is_available() or torch.version.cuda != expected["cuda"]:
                raise RuntimeError(
                    "The pinned CUDA runtime cannot run on this host; no version fallback is permitted"
                )
            print("GPU:", torch.cuda.get_device_name(self.device), flush=True)
        print(
            "Python:",
            actual_python,
            "Torch:",
            torch.__version__,
            "compiled CUDA:",
            torch.version.cuda,
            "device:",
            self.device,
            flush=True,
        )

    def arguments(self) -> SimpleNamespace:
        q = self.config["quantization"]
        if (q["weight_bits"], q["activation_bits"]) not in ((8, 8), (4, 8)):
            raise ValueError("Paper bit settings are W8A8 and W4A8")
        if q["weight_symmetric"] or not q["activation_symmetric"]:
            raise ValueError(
                "Paper OmniQuant settings require asymmetric weights and symmetric activations"
            )
        if not q["lwc"] or not q["let"] or q["epochs"] < 1:
            raise ValueError(
                "This trial must exercise learned clipping and transformations"
            )
        weight = dict(
            n_bits=q["weight_bits"],
            per_channel_axes=[0],
            symmetric=q["weight_symmetric"],
            dynamic_method=q["weight_quantization"],
            group_size=q["weight_group_size"],
            lwc=q["lwc"],
            disable_zero_point=False,
        )
        activation = dict(
            n_bits=q["activation_bits"],
            per_channel_axes=[],
            symmetric=q["activation_symmetric"],
            dynamic_method=q["activation_quantization"],
        )
        return SimpleNamespace(
            net="llama",
            nsamples=q["samples"],
            epochs=q["epochs"],
            batch_size=q["batch_size"],
            deactive_amp=q["deactivate_amp"],
            let=q["let"],
            lwc=q["lwc"],
            aug_loss=q["augmented_loss"],
            resume=None,
            alpha=q["alpha"],
            let_lr=q["let_lr"],
            lwc_lr=q["lwc_lr"],
            wd=q["weight_decay"],
            real_quant=False,
            output_dir=str(self.artifact),
            weight_quant_params=weight,
            act_quant_params=activation,
            q_quant_params=activation,
            k_quant_params=activation,
            v_quant_params=activation,
            p_quant_params=dict(n_bits=q["probability_bits"], metric="fix0to1"),
        )

    def load(self) -> tuple[Any, Any]:
        bundle = HuggingFaceModelLoader().load(
            self.checkpoint,
            Path(self.config["tokenizer_path"]),
            ModelLoadingConfig(**self.config["loading"]),
        )
        model: Any = bundle.model
        tokenizer = bundle.tokenizer
        if model.config.model_type != "llama":
            raise ValueError(
                "This OmniQuant prototype is validated for SmolLM/Llama only"
            )
        if self.config["loading"]["attention_implementation"] != "eager":
            raise ValueError(
                "The upstream OmniQuant prototype requires eager attention"
            )
        model.config.use_cache = False
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model, tokenizer

    def greedy(self, model: Any, input_ids: Any, eos_id: int) -> Any:
        current = input_ids.clone()
        with torch.inference_mode():
            for _ in range(self.config["max_new_tokens"]):
                logits = model(
                    input_ids=current,
                    attention_mask=torch.ones_like(current),
                    use_cache=False,
                    past_key_values=None,
                ).logits
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite output logits")
                token = logits[:, -1].argmax(dim=-1, keepdim=True)
                current = torch.cat((current, token), dim=-1)
                if token.item() == eos_id:
                    break
        return current

    def validate_operators(self, model: Any) -> int:
        QuantLinear = import_module("quantize.int_linear").QuantLinear

        operators = [
            module for module in model.modules() if isinstance(module, QuantLinear)
        ]
        q = self.config["quantization"]
        expected = (
            model.config.num_hidden_layers * self.config["linear_operators_per_layer"]
        )
        if len(operators) != expected or not all(
            module.use_act_quant
            and not module.use_weight_quant
            and not module.use_temporary_parameter
            for module in operators
        ):
            raise AssertionError("Missing or inactive OmniQuant operators")
        if not all(
            module.weight_quantizer.n_bits == q["weight_bits"]
            and module.act_quantizer.n_bits == q["activation_bits"]
            and not module.weight_quantizer.symmetric
            and module.act_quantizer.symmetric
            for module in operators
        ):
            raise AssertionError("Wrong OmniQuant bit/symmetry settings")
        return len(operators)

    def train(self) -> None:
        QuantLlamaDecoderLayer = import_module(
            "models.int_llama_layer"
        ).QuantLlamaDecoderLayer
        omniquant = import_module("quantize.omniquant").omniquant

        if (self.artifact / "model.pt").exists():
            raise FileExistsError(
                "The trial artifact exists; select restore or a fresh root"
            )
        self.artifact.mkdir(parents=True, exist_ok=True)
        model, tokenizer = self.load()
        encoded = tokenizer(
            self.config["prompt"],
            return_tensors="pt",
            add_special_tokens=self.config["add_special_tokens"],
        )
        prompt = {
            key: encoded[key].to(self.device) for key in ("input_ids", "attention_mask")
        }
        print(
            "BASELINE:",
            tokenizer.decode(
                self.greedy(model, prompt["input_ids"], tokenizer.eos_token_id)[0],
                skip_special_tokens=True,
            ),
            flush=True,
        )
        args = self.arguments()
        # Compare wrapper mathematics in FP32; upstream RMSNorm changes FP16
        # rounding order. A separate copy leaves training weights/buffers intact.
        probe_model = copy.deepcopy(model).float()
        with torch.inference_mode():
            baseline = probe_model(**prompt, use_cache=False).logits
        original = probe_model.model.layers[0]
        probe_model.model.layers[0] = (
            QuantLlamaDecoderLayer(probe_model.config, original, args)
            .to(self.device)
            .eval()
        )
        with torch.inference_mode():
            wrapped = probe_model(**prompt, use_cache=False).logits
        torch.testing.assert_close(
            wrapped,
            baseline,
            rtol=self.config["comparison_rtol"],
            atol=self.config["comparison_atol"],
        )
        del probe_model, original, baseline, wrapped
        dataset = load_from_disk(str(self.dataset))[self.config["dataset_split"]]
        tokens = tokenizer(
            self.config["text_separator"].join(dataset[self.config["text_column"]]),
            return_tensors="pt",
            add_special_tokens=self.config["add_special_tokens"],
        ).input_ids
        q = self.config["quantization"]
        randomizer = random.Random(q["seed"])
        batches = []
        for _ in range(q["samples"]):
            start = randomizer.randint(0, tokens.shape[1] - q["sequence_length"] - 1)
            inputs = tokens[:, start : start + q["sequence_length"]]
            batches.append((inputs, inputs.clone()))
        scales: dict[str, Any] = {}
        hooks: list[Any] = []
        try:
            for name, layer in model.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    hooks.append(layer.register_forward_hook(ScaleHook(name, scales)))
            with torch.inference_mode():
                for inputs, _ in batches:
                    model(inputs.to(self.device), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        wrapper = SimpleNamespace(
            model=model,
            device=self.device,
            _device=self.device,
            seqlen=q["sequence_length"],
        )
        omniquant(
            wrapper, args, batches, scales, None, logging.getLogger("omniquant-smoke")
        )
        model.to(self.device).eval()
        active = self.validate_operators(model)
        updated = sum(
            bool((parameter.detach() != self.config["lwc_initial_value"]).any())
            for name, parameter in model.named_parameters()
            if "bound_factor" in name
        )
        if updated == 0:
            raise AssertionError("No learned clipping parameter changed")
        with torch.inference_mode():
            expected = model(**prompt, use_cache=False, past_key_values=None).logits
        if not torch.isfinite(expected).all():
            raise FloatingPointError("Nonfinite quantized logits")
        torch.save(
            {
                "state": model.state_dict(),
                "input_ids": prompt["input_ids"],
                "attention_mask": prompt["attention_mask"],
                "expected_logits": expected.cpu(),
            },
            self.artifact / "model.pt",
        )
        output = tokenizer.decode(
            self.greedy(model, prompt["input_ids"], tokenizer.eos_token_id)[0],
            skip_special_tokens=True,
        )
        print("QUANTIZED:", output, flush=True)
        print(
            "Active OmniQuant operators:",
            active,
            "updated LWC parameters:",
            updated,
            flush=True,
        )
        (self.root / "training_result.json").write_text(
            json.dumps(
                {
                    "output": output,
                    "active_operators": active,
                    "updated_lwc_parameters": updated,
                    "device": str(self.device),
                    "python": sys.version,
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "config": self.config,
                },
                indent=2,
            )
        )

    def restore(self) -> None:
        QuantLlamaDecoderLayer = import_module(
            "models.int_llama_layer"
        ).QuantLlamaDecoderLayer

        saved = torch.load(
            self.artifact / "model.pt", map_location=self.device, weights_only=True
        )
        model, tokenizer = self.load()
        args = self.arguments()
        for index, original in enumerate(model.model.layers):
            wrapped = QuantLlamaDecoderLayer(model.config, original, args)
            wrapped.set_quant_state(False, True)
            model.model.layers[index] = wrapped
        current = model.state_dict()
        for key, value in saved["state"].items():
            if key in current:
                continue
            parent, name = key.rsplit(".", 1)
            module = model.get_submodule(parent)
            if hasattr(module, name):
                delattr(module, name)
            if "smooth_" in name:
                module.register_parameter(
                    name,
                    torch.nn.Parameter(torch.empty_like(value), requires_grad=False),
                )
            elif name in {"bias", "scales", "zeros"}:
                module.register_buffer(name, torch.empty_like(value))
            else:
                raise ValueError(f"Unrecognized saved OmniQuant state: {key}")
        model.load_state_dict(saved["state"], strict=True)
        model.to(self.device).eval()
        active = self.validate_operators(model)
        with torch.inference_mode():
            actual = model(
                input_ids=saved["input_ids"],
                attention_mask=saved["attention_mask"],
                use_cache=False,
                past_key_values=None,
            ).logits
        torch.testing.assert_close(
            actual.cpu(),
            saved["expected_logits"].cpu(),
            rtol=self.config["comparison_rtol"],
            atol=self.config["comparison_atol"],
        )
        output = tokenizer.decode(
            self.greedy(
                model,
                tokenizer(
                    self.config["prompt"],
                    return_tensors="pt",
                    add_special_tokens=self.config["add_special_tokens"],
                ).input_ids.to(self.device),
                tokenizer.eos_token_id,
            )[0],
            skip_special_tokens=True,
        )
        print("RESTORED:", output, flush=True)
        print(
            "Strict state, active OmniQuant operators and reference logits: PASS",
            flush=True,
        )
        (self.root / "restore_result.json").write_text(
            json.dumps(
                {"output": output, "active_operators": active, "logits_match": True},
                indent=2,
            )
        )
