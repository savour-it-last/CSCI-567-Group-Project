import copy
import random
from dataclasses import replace
from importlib import import_module
from typing import Any, Literal, cast

from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt

from src.models.base import LoadedModel, ModelBundle
from src.models.cpu_quantizer import BaseCPUQuantizer, CPUQuantizationResult
from src.pipelines.quantizer_source import QuantizerSourceSettings


class SpinQuantCPUSettings(BaseModel):
    source: QuantizerSourceSettings
    weight_bits: Literal[4, 8]
    activation_bits: Literal[8]
    weight_symmetric: Literal[False]
    activation_symmetric: Literal[False]
    key_bits: Literal[16]
    value_bits: Literal[16]
    optimization_steps: PositiveInt
    learning_rate: PositiveFloat
    train_batch_size: PositiveInt
    seed: NonNegativeInt
    calibration_max_length: PositiveInt
    add_special_tokens: bool
    text_separator: str
    round_to_nearest: Literal[True]
    weight_clipping: bool
    # Validated direct upstream arguments; method-owned fields cannot be overridden.
    ptq_overrides: dict[str, str | int | float | bool]


class SpinQuantCPUConfig(BaseModel):
    method: Literal["spinquant"]
    implementation: Literal["cpu"]
    settings: SpinQuantCPUSettings


class SpinQuantCPUQuantizer(BaseCPUQuantizer):
    REVISION = "8f47aa3f00e8662caf1a484153920a07e5281c3a"
    PATCH = "spinquant_cpu.patch"

    def __init__(self, settings: SpinQuantCPUSettings) -> None:
        self.settings = settings
        if settings.source.revision != self.REVISION:
            raise ValueError("Unsupported SpinQuant revision")

    def arguments(self, *, weights: bool) -> Any:
        # Use the official parser defaults without reading this process's CLI.
        process = import_module("utils.process_args")
        import sys

        previous = sys.argv
        try:
            sys.argv = [previous[0]]
            args, _ = process.parser_gen()
        finally:
            sys.argv = previous
        for name, value in self.settings.ptq_overrides.items():
            if not hasattr(args, name) or name in {
                "rotate",
                "w_bits",
                "a_bits",
                "k_bits",
                "v_bits",
                "w_asym",
                "a_asym",
                "w_rtn",
                "w_clip",
                "seed",
                "load_qmodel_path",
                "save_qmodel_path",
                "optimized_rotation_path",
                "export_to_et",
            }:
                raise ValueError(f"Unknown or reserved SpinQuant option: {name}")
            setattr(args, name, value)
        args.rotate = False
        args.w_bits = self.settings.weight_bits if weights else 16
        args.a_bits, args.k_bits, args.v_bits = (
            self.settings.activation_bits,
            self.settings.key_bits,
            self.settings.value_bits,
        )
        args.a_asym = args.w_asym = True
        args.w_rtn, args.w_clip = (
            self.settings.round_to_nearest,
            self.settings.weight_clipping,
        )
        args.seed = self.settings.seed
        args.load_qmodel_path = args.save_qmodel_path = None
        args.optimized_rotation_path = None
        args.export_to_et = False
        return args

    def construct(self, architecture: Any, dtype: Any) -> Any:
        model = (
            import_module("eval_utils.modeling_llama")
            .LlamaForCausalLM(architecture)
            .to(dtype=dtype)
        )
        return self.wrap(model)

    def wrap(self, model: Any) -> Any:
        model = import_module("eval_utils.main").ptq_model(
            self.arguments(weights=False), model
        )
        quant = import_module("utils.quant_utils")
        hadamard = import_module("utils.hadamard_utils")
        for name, layer in quant.find_qlayers(model).items():
            if "down_proj" in name:
                layer.had_K, layer.K = hadamard.get_hadK(model.config.intermediate_size)
                layer.online_full_had = True
                layer.fp32_had = self.settings.ptq_overrides.get("fp32_had", False)
        return model

    def convert(self, bundle: ModelBundle, texts: list[str]) -> CPUQuantizationResult:
        if bundle.device != "cpu":
            raise ValueError("SpinQuant CPU implementation requires device: cpu")
        torch = import_module("torch")
        original = cast(Any, bundle.model)
        if original.config.model_type != "llama":
            raise ValueError("SpinQuant CPU currently supports SmolLM/Llama")
        config = copy.deepcopy(original.config)
        config.tie_word_embeddings = False
        config.use_cache = False
        dtype = next(original.parameters()).dtype
        training = (
            import_module("train_utils.modeling_llama_quant")
            .LlamaForCausalLM(config)
            .to(dtype=dtype)
        )
        training.load_state_dict(original.state_dict(), strict=True)
        args = self.arguments(weights=False)
        training = import_module("train_utils.main").prepare_model(args, training)
        for parameter in training.parameters():
            parameter.requires_grad_(False)
        torch.manual_seed(self.settings.seed)
        random.seed(self.settings.seed)
        hadamard = import_module("utils.hadamard_utils")
        training.R1 = torch.nn.ParameterDict(
            {
                "weight": torch.nn.Parameter(
                    hadamard.random_hadamard_matrix(config.hidden_size, "cpu").float()
                )
            }
        )
        for layer in training.model.layers:
            layer.self_attn.R2 = torch.nn.ParameterDict(
                {
                    "weight": torch.nn.Parameter(
                        hadamard.random_hadamard_matrix(
                            config.hidden_size // config.num_attention_heads, "cpu"
                        ).float()
                    )
                }
            )
        parameters = [training.R1.weight] + [
            layer.self_attn.R2.weight for layer in training.model.layers
        ]
        initial = [parameter.detach().clone() for parameter in parameters]
        tokens = cast(Any, bundle.tokenizer)(
            self.settings.text_separator.join(texts),
            return_tensors="pt",
            add_special_tokens=self.settings.add_special_tokens,
        ).input_ids
        length = self.settings.calibration_max_length
        if tokens.shape[1] < length:
            raise ValueError("Calibration text is shorter than the configured window")
        generator = random.Random(self.settings.seed)
        batches = [
            tokens[:, start : start + length]
            for start in [generator.randint(0, tokens.shape[1] - length) for _ in texts]
        ]
        optimizer = import_module("train_utils.optimizer").SGDG(
            parameters, lr=self.settings.learning_rate, stiefel=True
        )
        losses = []
        training.train()
        for step in range(self.settings.optimization_steps):
            batch = torch.cat(
                [
                    batches[
                        (step * self.settings.train_batch_size + index) % len(batches)
                    ]
                    for index in range(self.settings.train_batch_size)
                ]
            )
            optimizer.zero_grad()
            loss = training(input_ids=batch, labels=batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("SpinQuant rotation loss is nonfinite")
            loss.backward()
            if any(
                parameter.grad is None or not torch.isfinite(parameter.grad).all()
                for parameter in parameters
            ):
                raise FloatingPointError("Missing or nonfinite rotation gradient")
            optimizer.step()
            losses.append(float(loss.detach()))
        changed = sum(
            not torch.equal(parameter, before)
            for parameter, before in zip(parameters, initial, strict=True)
        )
        if not changed:
            raise AssertionError("No learned rotation changed")
        rotations = {
            "R1": training.R1.weight.detach().clone(),
            **{
                f"model.layers.{index}.self_attn.R2": layer.self_attn.R2.weight.detach().clone()
                for index, layer in enumerate(training.model.layers)
            },
        }
        del training, optimizer, parameters, initial, loss
        model = (
            import_module("eval_utils.modeling_llama")
            .LlamaForCausalLM(config)
            .to(dtype=dtype)
        )
        # Load the complete HF state, including a cloned tied lm_head. Loading an
        # untied config directly from safetensors would leave that head random.
        model.load_state_dict(original.state_dict(), strict=True)
        args = self.arguments(weights=True)
        args.rotate = True
        args.optimized_rotation_path = "in_memory"
        args.optimized_rotations = rotations
        model = import_module("eval_utils.main").ptq_model(args, model)
        model.eval()
        converted = tuple(
            name
            for name, _ in import_module("utils.quant_utils")
            .find_qlayers(model)
            .items()
            if name.startswith("model.layers.")
        )
        return CPUQuantizationResult(
            replace(bundle, model=cast(LoadedModel, model)),
            {
                "rotations": rotations,
                "losses": torch.tensor(losses),
                "changed_rotations": changed,
            },
            converted,
        )
