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
Qwen2.5-1.5B SmoothQuant uses SDPA attention during FP16 calibration to avoid
overflowing Q/K products contaminating the activation scales. SmoothQuant rejects
non-finite calibration scales before smoothing, and checks weights after both
smoothing and quantization before publishing a checkpoint. These checks do not
repair older invalid checkpoints: move their `cases/<model>/<variant>` and
`quantized/<model>/<variant>` folders aside before regenerating them. Calibration
sample counts, bit widths, alpha, and upstream compatibility patches are unchanged.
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

## Targeted retry for nonfinite Qwen OmniQuant loss

If only `qwen25_15b/omniquant_w8a8` and `omniquant_w4a8` fail with nonfinite
loss, do not discard successful cases or rerun all models. The trace alone
cannot identify whether the reference activations, quantized outputs, or
optimizer updates first became nonfinite. The patched error now includes the
layer, epoch, batch, loss, and reference/output finiteness to help diagnose it.

The following is a controlled retry with FP32 loading and lower learning rates,
not a guarantee that numerical instability is resolved. The source patch honors
the loaded model dtype instead of unconditionally casting optimized layers to
FP16. Existing default FP16 runs retain their FP16 casting behavior.
FP32 may need substantially more GPU memory and checkpoint space.

Sync the updated script and both OmniQuant patches to the Linux checkout first.
Build under a new tag to retain the old image for existing artifacts:

```bash
docker build --target quantization -t csci567-quantization:qwen-omni-fp32-buffers .

original_dir=/workspace/five_model_quantization

docker run -d --rm --gpus all --ipc=host \
  --name qwen15b-omniquant-retry \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/data/hf_cache \
  -e TOKENIZERS_PARALLELISM=false \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,source=$(pwd),target=/app,readonly" \
  --mount "type=bind,source=$original_dir,target=/data" \
  --entrypoint python \
  csci567-quantization:qwen-omni-fp32-buffers \
  -m scripts.quantize_five_models \
  --output-root /data/retries/qwen15b_omniquant_fp32_buffers --inputs-root /data \
  --models qwen25_15b --methods omniquant \
  --omniquant-dtype float32 \
  --omniquant-let-lr 0.0005 --omniquant-lwc-lr 0.001

docker logs -f qwen15b-omniquant-retry
```

`--inputs-root /data` reuses the old run's locked revision, model weights, and
WikiText2 dataset. A missing locked revision is rejected instead of modifying the
shared revision file. New checkpoints, configs, logs, and measurements go into
`/workspace/five_model_quantization/retries/qwen15b_omniquant_fp32_buffers/`
on the host, keeping the original case folders intact. Loading retry checkpoints
later requires the same original-folder mount at `/data`. Keep old artifacts with
their matching old image/source: changing a patch changes its source identity.

The patches also detach the original frozen weight and bias when registering them
as `QuantLinear` buffers. Without detaching, a no-op `.float()` conversion can
leave a `Parameter` object in a buffer. Assigning that object to `temp_weight`
accidentally registers a parameter; the next assignment of a quantized tensor
then raises `TypeError`. This fix preserves buffer values and allows gradients
through the learned clipping parameters, without training the base weights.

To run the tiny CPU-only regression against the image's actual patched source:

```bash
docker run --rm --entrypoint python csci567-quantization:qwen-omni-fp32-buffers \
  -m scripts.check_omniquant_buffers_real --source /opt/omniquant
```

Compare results with their actual recorded dtype and settings. An FP32 retry has
a different timing/memory protocol from the default FP16 run.

## Model information checked

The Hub configurations identify SmolLM2 as Llama and Qwen2.5 as Qwen2:

- [SmolLM2-135M config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/main/config.json)
- [SmolLM2-360M config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/raw/main/config.json)
- [SmolLM2-1.7B config](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/raw/main/config.json)
- [Qwen2.5-0.5B config](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json)
- [Qwen2.5-1.5B config](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json)
