# Save all five models and their quantized checkpoints

`scripts/quantize_five_models.py` runs SmoothQuant, OmniQuant, and SpinQuant at
W8A8 and W4A8 for each of these exact base models (30 checkpoints):

| Key | Hugging Face model ID |
| --- | --- |
| `smollm2_135m` | `HuggingFaceTB/SmolLM2-135M` |
| `qwen25_05b` | `Qwen/Qwen2.5-0.5B` |
| `smollm2_360m` | `HuggingFaceTB/SmolLM2-360M` |
| `smollm2_17b` | `HuggingFaceTB/SmolLM2-1.7B` |
| `qwen25_15b` | `Qwen/Qwen2.5-1.5B` |

These are **SmolLM2**, rather than the original SmolLM models in the smoke YAML.
The script uses the existing CUDA recipes in
`configs/all_quantizers_cuda_smoke.yaml` as templates, with quantization-only
stages, one saved artifact per case, and no benchmark suite or FP16 experiment.
It never installs dependencies at runtime. Use the project's quantization image,
including its pinned patched quantizers and compiled Hadamard extension.

## Linux Docker commands

Run from the repository root. Put output on a disk with enough free space;
`/workspace` is an example. Create the folder as your user before starting Docker.

```bash
output_dir=work/five_model_quantization
mkdir -p "$output_dir"

# Preview all 30 cases; no downloads, writes, or GPU use.
docker run --rm --entrypoint python \
  --mount "type=bind,source=$(pwd),target=/app,readonly" \
  csci567-quantization \
  -m scripts.quantize_five_models --output-root /data --plan

# Download, quantize serially, and verify each checkpoint in a fresh process.
docker run --rm --gpus all --ipc=host \
  --name five-model-quantization \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/data/hf_cache \
  -e TOKENIZERS_PARALLELISM=false \
  -e PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,source=$(pwd),target=/app,readonly" \
  --mount "type=bind,source=$output_dir,target=/data" \
  --entrypoint python \
  csci567-quantization \
  -m scripts.quantize_five_models --output-root /data
```

The read-only repository mount makes the new script available in an existing
image without rebuilding it. It does not replace the image's installed runtime
or `/opt` quantizer sources. Keep the repository's patches compatible with the
sources baked into the image. Run only one writer against an output folder.

The larger models may exceed a 10 GB GPU, especially SpinQuant, which constructs
additional model copies. A successful small-model smoke does not establish that
all 30 cases fit. Failures are recorded, other cases continue, and the script
returns a nonzero exit code if any requested case fails.

## Settings

Defaults are 128 nonblank WikiText2 training texts, calibration length 512,
five OmniQuant epochs, and 100 SpinQuant optimization steps. OmniQuant uses
FP32 optimization (`deactivate_amp: true`), while loading weights as FP16.
These are configurable calibration settings, not a claim of paper reproduction:

```text
--calibration-samples 128 --calibration-length 512
--omniquant-epochs 5 --spinquant-steps 100 --device cuda:0
```

For one case, append:

```text
--models smollm2_135m --methods smoothquant --weight-bits 8
```

`--plan` validates generated configurations and prints their checkpoint paths.
It uses the label `main` only for the preview. Actual execution resolves each
model's Hub commit and saves it in `model_revisions.json` before downloading;
future invocations use the same commit without consulting the Hub again.
Private/gated Hub access, if needed, uses the normal `HF_TOKEN` environment
variable. The five requested repositories are public base-model repositories.

## Output and reuse

```text
/data/
  model_revisions.json
  full_models/<model_key>/
  datasets/wikitext2/
  quantized/<model_key>/<method>_w<bits>a8/checkpoint/
    artifact.yaml
    model.pt
    config.json
    tokenizer files...
  cases/<model_key>/<method>_w<bits>a8/
    config.yaml
    request.json
    pipeline.log
    quantization_cost.csv
    restore_passed.json
  summary.json
```

Repeat the same command with the same mount paths and settings to reuse completed
checkpoints. The script checks the saved request (including patch identity),
checkpoint manifest, and successful restore marker before skipping a case. A
checkpoint saved just before an interruption is restored on retry without
requantizing it. Partial model downloads remain under `.downloads/` and resume
on the next attempt. Completed model/dataset folders are published only after
the download succeeds. Unverified folders and changed settings are rejected;
choose a new output folder instead of overwriting existing checkpoints.

`summary.json` describes the latest invocation. Each case also retains its own
config, request, logs, measurements, and restore marker across invocations.

To load one saved checkpoint through the production pipeline in the same image,
use its generated config, with the same `/data` mount:

```text
python -m src.pipeline_runner \
  --config /data/cases/smollm2_135m/smoothquant_w8a8/config.yaml --modules load
```

**Checkpoint format:** these are the project's native floating-point
quantization-simulation artifacts, not packed INT4/INT8 deployment exports.
They require the matching project loader/quantizer implementation. Saving them
does not establish integer memory savings, compressed storage, or faster
inference; 30 checkpoints can take substantial disk space.

## Model information checked

The Hub configurations identify SmolLM2 as Llama and Qwen2.5 as Qwen2:

- [SmolLM2-135M config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/main/config.json)
- [SmolLM2-360M config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/raw/main/config.json)
- [SmolLM2-1.7B config](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/raw/main/config.json)
- [Qwen2.5-0.5B config](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json)
- [Qwen2.5-1.5B config](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json)
