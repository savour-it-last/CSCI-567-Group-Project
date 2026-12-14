# Saved evaluation configuration audit

The authoritative saved cohort contains five models, seven conditions per model,
and five fixed 1,000-question accuracy subsets: 175 completed accuracy jobs.
There are 34 completed WikiText2 perplexity jobs out of 35. The missing original
result is SmolLM2-360M SmoothQuant W8A8; preserve its FP16 eager overflow as a
failure. Its separate SDPA sensitivity check is not part of this cohort.

## Which saved outputs to use

Under `/workspace/five_model_quantization`, use:

| Models | Evaluation root |
| --- | --- |
| SmolLM2-135M, SmolLM2-1.7B, Qwen2.5-0.5B | `accuracy_perplexity_subset` |
| SmolLM2-360M, Qwen2.5-1.5B | `accuracy_perplexity_subset_fp16_v2` |

Older attempts remain diagnostic history. Do not combine their partial rows with
these results. Each job preserves its request, config, raw CSV and environment
sidecar. Preparation recipes are in `cases/<model>/<variant>/config.yaml`;
quantized artifacts retain `artifact.yaml`. All 30 quantized artifact recipes
match their corresponding preparation YAMLs exactly.

## Settings shared and settings that differ

- Accuracy uses the same selected source questions, seed 42, for every condition.
  Both sum and per-character choice scoring are retained.
- Calibration uses 128 nonblank WikiText2 training texts, minimum 128 characters,
  shuffle seed 42, and a maximum calibration sequence length of 512.
- SmoothQuant settings are identical across models within each bit setting.
  SpinQuant settings are also identical across models within each bit setting.
- OmniQuant uses five epochs, batch size one, LET and LWC, and seed 2.
  **Qwen1.5B uses LET LR 0.0005 and LWC LR 0.001; the others use 0.005 and 0.01.**
  Its preparation YAML selects FP32, whereas other OmniQuant cases select FP16.
- Qwen1.5B SmoothQuant preparation uses SDPA; other SmoothQuant preparation uses
  eager attention. Authoritative evaluation loads all conditions as FP16, but
  Qwen1.5B baseline/SmoothQuant/SpinQuant use SDPA, and OmniQuant uses eager
  attention with FP32 Q/K products and its activation quantizers retained.
  Other models use eager attention without that Qwen stability policy.

These are material execution/optimization differences, not an architecture-only
controlled comparison. No base-model supervised finetuning was performed:
OmniQuant optimizes LET/LWC and SpinQuant optimizes rotations. Dataset selection,
calibration shuffle, and quantizer optimization seeds have different roles;
one does not substitute for repeated optimization seeds. Evaluation hardware
consistency does not establish comparable hardware for historical quantization
cost measurements.

## Saved-data calculations

Run the existing `accuracy` pipeline stage on all seven conditions for a model,
with `baseline_variant: fp16`, to calculate retention from saved choice scores.
Retention is quantized accuracy divided by that model's own baseline accuracy.
Use identical question identities and an explicit scoring rule. Missing
perplexity must remain missing; do not silently omit it from a composite that
requires a complete task suite.

The offline audit exports both scoring rules and paired, category-stratified
10,000-replicate bootstrap percentile intervals (seed 20261214). These intervals
are pointwise and conditional on the saved checkpoints and sampled questions;
they do not measure optimization-seed variation or establish architectural
causality. The equal-task mean accuracy retention excludes perplexity and is
not the paper's SLMQ_perf composite. Raw results remain unchanged.

For the source paper's reported degradation versus our numerical overflow, see
[the failure note](FULL_EXPERIMENTS.md#paper-reported-degradation-versus-our-numerical-failure).
