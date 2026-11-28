import logging
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import yaml
from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt

from scripts.reproduction import ReproductionCLI, ReproductionConfig, SourceSettings
from src.models.model_loader import HuggingFaceModelLoader
from src.pipeline_runner import ModelLoadingPipelineRunner
from src.utils import PathUtils


class SpinQuantPrototypeSettings(BaseModel):
    source: SourceSettings
    weight_bits: Literal[4, 8]
    activation_bits: Literal[8]
    weight_symmetric: Literal[False]
    activation_symmetric: Literal[False]
    key_bits: Literal[16]
    value_bits: Literal[16]
    optimization_weight_bits: Literal[16]
    optimization_steps: PositiveInt
    learning_rate: PositiveFloat
    train_batch_size: PositiveInt
    seed: NonNegativeInt
    round_to_nearest: bool
    weight_clipping: bool
    # Direct upstream options, validated against the pinned parser's attributes.
    # This map lets additional upstream knobs stay configurable without a duplicate CLI.
    ptq_overrides: dict[str, str | int | float | bool]


class SpinQuantReproductionConfig(ReproductionConfig):
    spinquant_prototype: SpinQuantPrototypeSettings


class SpinQuantReproduction:
    """CUDA-only upstream prototype. Not registered as a production quantizer."""

    @staticmethod
    def recipe(config: SpinQuantReproductionConfig) -> dict[str, Any]:
        assert config.model_loading is not None
        calibration = config.experiments.quantization_cost
        if calibration is None:
            raise ValueError("Calibration source is required")
        return {
            "model": config.models[config.run.model].model_dump(mode="json"),
            "dtype": config.model_loading.dtype,
            "prototype": config.spinquant_prototype.model_dump(mode="json"),
            "calibration": {
                "source": config.datasets[calibration.dataset].model_dump(mode="json"),
                "split": calibration.split,
                "text_column": calibration.text_column,
                "records": config.reproduction.calibration_records,
                "length": config.reproduction.calibration_max_length,
            },
        }

    @staticmethod
    def arguments(
        config: SpinQuantReproductionConfig, rotation: Path, *, restore: bool
    ) -> Any:
        settings = config.spinquant_prototype
        reserved = {
            "rotate",
            "optimized_rotation_path",
            "w_bits",
            "a_bits",
            "k_bits",
            "v_bits",
            "w_asym",
            "a_asym",
            "w_rtn",
            "w_clip",
            "nsamples",
            "seed",
            "load_qmodel_path",
            "save_qmodel_path",
            "export_to_et",
        }
        if reserved.intersection(settings.ptq_overrides):
            raise ValueError(
                "Use the named prototype settings for reserved PTQ options"
            )
        # parse_known_args ignores this script's --config/--restore arguments.
        args, _ = import_module("utils.process_args").parser_gen()
        for name, value in settings.ptq_overrides.items():
            if not hasattr(args, name):
                raise ValueError(f"Unknown pinned SpinQuant option: {name}")
            setattr(args, name, value)
        args.rotate = True
        args.optimized_rotation_path = str(rotation)
        # On restore only construct the same rotation/activation wrappers, then
        # load the already quantized tensor state. Never round the saved weights again.
        args.w_bits = (
            settings.optimization_weight_bits if restore else settings.weight_bits
        )
        args.a_bits, args.k_bits, args.v_bits = (
            settings.activation_bits,
            settings.key_bits,
            settings.value_bits,
        )
        args.w_asym, args.a_asym = (
            not settings.weight_symmetric,
            not settings.activation_symmetric,
        )
        args.w_rtn, args.w_clip = settings.round_to_nearest, settings.weight_clipping
        args.nsamples = config.reproduction.calibration_records
        args.seed = settings.seed
        args.load_qmodel_path, args.save_qmodel_path = None, None
        args.export_to_et = False
        return args

    @staticmethod
    def optimize(
        config: SpinQuantReproductionConfig, source: Path, full: Path, output: Path
    ) -> None:
        assert (
            config.model_loading is not None
            and config.experiments.quantization_cost is not None
        )
        settings, smoke = config.spinquant_prototype, config.reproduction
        calibration = config.experiments.quantization_cost
        if calibration.split != "train" or calibration.text_column != "text":
            raise ValueError(
                "This pinned SpinQuant prototype supports the WikiText2 train/text input only"
            )
        dataset = config.datasets[calibration.dataset]
        environment = {
            **os.environ,
            "SPINQUANT_DATASET_PATH": str(
                PathUtils.resolve(
                    config.top_level_path, config.paths.datasets / dataset.folder
                )
            ),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "SPINQUANT_CALIBRATION_RECORDS": str(smoke.calibration_records),
        }
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            str(source / "optimize_rotation.py"),
            "--input_model",
            str(full),
            "--output_rotation_path",
            str(output / "rotation"),
            "--output_dir",
            str(output / "training"),
            "--logging_dir",
            str(output / "logs"),
            "--model_max_length",
            str(smoke.calibration_max_length),
            "--max_steps",
            str(settings.optimization_steps),
            "--per_device_train_batch_size",
            str(settings.train_batch_size),
            "--learning_rate",
            str(settings.learning_rate),
            "--seed",
            str(settings.seed),
            "--fp16",
            str(config.model_loading.dtype == "float16"),
            "--bf16",
            str(config.model_loading.dtype == "bfloat16"),
            "--save_safetensors",
            "False",
            "--report_to",
            "none",
            "--logging_steps",
            "1",
            "--w_bits",
            str(settings.optimization_weight_bits),
            "--a_bits",
            str(settings.activation_bits),
            "--k_bits",
            str(settings.key_bits),
            "--v_bits",
            str(settings.value_bits),
            "--a_asym",
            "--w_asym",
        ]
        # Match rotation training's activation quantization to evaluation settings.
        for name, value in settings.ptq_overrides.items():
            if isinstance(value, bool):
                command.append(f"--{'' if value else 'no-'}{name}")
            else:
                command.extend((f"--{name}", str(value)))
        subprocess.run(command, cwd=source, env=environment, check=True)

    def run(self, config: SpinQuantReproductionConfig, *, restore: bool) -> str:
        ReproductionCLI.validate_environment(config, cuda_only=True)
        assert config.model_loading is not None
        if config.model_loading.device not in {"cuda", "cuda:0"}:
            raise ValueError(
                "The single-process upstream trainer uses visible cuda:0; select the physical GPU with CUDA_VISIBLE_DEVICES"
            )
        if config.model_loading.dtype not in {"float16", "bfloat16"}:
            raise ValueError("The SpinQuant prototype requires float16 or bfloat16")
        settings = config.spinquant_prototype
        if (
            not settings.round_to_nearest
            and config.reproduction.calibration_max_length != 2048
        ):
            raise ValueError(
                "Pinned upstream GPTQ requires calibration_max_length: 2048"
            )
        source = ReproductionCLI.source(
            config, settings.source, "spinquant_compat.patch", prepare=False
        )
        # Check the compiled dependency before downloading/loading any model.
        import_module("fast_hadamard_transform")
        sys.path.insert(0, str(source))
        torch, transformers = import_module("torch"), import_module("transformers")
        output = ReproductionCLI.output(config, "spinquant", settings.weight_bits)
        state_path, manifest_path = output / "model.pt", output / "recipe.yaml"
        if restore and not state_path.exists():
            raise FileNotFoundError(state_path)
        if state_path.exists():
            logging.warning(
                "SpinQuant repro artifact exists; restoring: %s", state_path
            )
            restore = True
            if yaml.safe_load(manifest_path.read_text()) != self.recipe(config):
                raise ValueError(
                    "Saved SpinQuant recipe differs; choose a fresh output_path"
                )
        ReproductionCLI.inputs(config)
        full, tokenizer_path = ModelLoadingPipelineRunner(
            config, HuggingFaceModelLoader()
        ).full_paths()
        architecture = transformers.AutoConfig.from_pretrained(
            str(full), local_files_only=True
        )
        if architecture.model_type != "llama":
            raise ValueError(
                "This upstream prototype targets SmolLM/Llama only; Qwen needs a separate validated adaptation"
            )
        # Validate upstream arguments before spending time learning rotations.
        rotation = output / "rotation/R.bin"
        args = self.arguments(config, rotation, restore=restore)
        rotation_recipe = output / "rotation_recipe.yaml"
        if not restore:
            output.mkdir(parents=True, exist_ok=True)
            if rotation.exists():
                if not rotation_recipe.exists() or yaml.safe_load(
                    rotation_recipe.read_text()
                ) != self.recipe(config):
                    raise ValueError(
                        "Existing rotation has no matching recipe; select a fresh output_path"
                    )
                logging.warning("Learned rotation exists; reusing: %s", rotation)
            else:
                self.optimize(config, source, full, output)
                rotation_recipe.write_text(yaml.safe_dump(self.recipe(config)))
        if not rotation.is_file():
            raise FileNotFoundError(rotation)
        # Preserve tied embeddings exactly as the upstream entry point does.
        tied = architecture.tie_word_embeddings
        architecture.tie_word_embeddings = False
        model = import_module(
            "eval_utils.modeling_llama"
        ).LlamaForCausalLM.from_pretrained(
            str(full),
            config=architecture,
            torch_dtype=getattr(torch, config.model_loading.dtype),
            local_files_only=True,
        )
        if tied:
            model.lm_head.weight.data = model.model.embed_tokens.weight.data.clone()
        model = model.to(config.model_loading.device).eval()
        assert config.experiments.quantization_cost is not None
        dataset = config.datasets[config.experiments.quantization_cost.dataset]
        os.environ["SPINQUANT_DATASET_PATH"] = str(
            PathUtils.resolve(
                config.top_level_path, config.paths.datasets / dataset.folder
            )
        )
        model = import_module("eval_utils.main").ptq_model(
            args, model, SimpleNamespace(input_model=str(full))
        )
        if restore:
            model.load_state_dict(
                torch.load(
                    state_path,
                    map_location=config.model_loading.device,
                    weights_only=True,
                ),
                strict=True,
            )
        else:
            # Save before token-dependent activation buffers are populated/freed.
            torch.save(model.state_dict(), state_path)
            manifest_path.write_text(yaml.safe_dump(self.recipe(config)))
        tokenizer = HuggingFaceModelLoader.load_tokenizer(
            tokenizer_path, config.model_loading
        )
        model.to(config.model_loading.device).eval()
        return ReproductionCLI.generate(
            model, tokenizer, config.model_loading.device, config.reproduction
        )

    def main(self) -> None:
        config, restore, prepare = ReproductionCLI.read(SpinQuantReproductionConfig)
        if prepare:
            path = ReproductionCLI.source(
                config,
                config.spinquant_prototype.source,
                "spinquant_compat.patch",
                prepare=True,
            )
            print(f"Prepared {path}; no model loaded")
            return
        print(self.run(config, restore=restore))


if __name__ == "__main__":
    SpinQuantReproduction().main()
