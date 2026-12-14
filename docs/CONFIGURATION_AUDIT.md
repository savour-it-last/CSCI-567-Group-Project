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

## Qwen failure diagnostic limits

The saved Qwen1.5B SmoothQuant evaluation logs report a Pydantic validation
failure for `LikelihoodOutput.log_probability_sum` with `input_value=nan`.
The attention stability adjustment addresses overflowing eager FP16 Q/K products;
SmoothQuant calibration can also propagate nonfinite scales into weights.
OmniQuant had a separate nonfinite optimization-loss failure. Its working retry
changed both preparation precision to FP32 and LET/LWC learning rates. We have
not established which change resolved that failure or the first nonfinite
operation in the original OmniQuant optimization. Do not attribute the recovery
to one change alone. A small diagnostic run demonstrates execution on its tested
inputs, not full-dataset accuracy. The prepared Qwen base-config queue has not
been launched; it remains paused.

## Adjusted SmolLM2-360M perplexity evaluation

Use `configs/smollm360_perplexity_sdpa_baseline.yaml` and
`configs/smollm360_perplexity_sdpa.yaml` for a separately labelled matched pair.
The model-execution change from the failed run is
`model_loading.attention_implementation: eager -> sdpa`, applied to the baseline
as well as SmoothQuant W8A8. FP16 loading, existing checkpoint, quantization
recipe/calibration, WikiText2 input, 2,048-token windows, dropped remainder and
FP32 log-probability calculation remain fixed. There is no requantization.

Output roots are `/data/smollm360_perplexity_sdpa_baseline` and
`/data/smollm360_perplexity_sdpa_retry` inside Docker, corresponding to the same
folders under `/workspace/five_model_quantization` on the host. Both use protocol
`subset_saved_models_sdpa_retry_v1`; the original failed output remains intact.
These configs select only the perplexity experiment and saved-data calculator;
the existing accuracy results retain their original eager execution policy.
Do not silently mix protocols in a composite. This adjustment is our disclosed
numerical execution policy, not a remedy documented in the source paper.

The adjusted full-corpus execution completed with finite scores for all 148
windows (302,956 scored tokens) in each condition: baseline perplexity
11.472406973863109 and SmoothQuant W8A8 perplexity 11.676971775886095. This includes
the previously failing `tokens:49152:51200` window. Independent NLL/token
recalculation matches each summary, and the checkpoint SHA-256 is unchanged.
The execution log and machine-readable verification are under
`/workspace/anair14/smollm360_sdpa_evaluation_20261214/`. The original evaluation
cohort and its recorded failure remain unchanged; these are the separate adjusted
perplexity results, not a rerun of the accuracy suite.

The paired accuracy rerun is restricted to SmolLM2-360M `fp16` and
`smoothquant_w8a8`, both with SDPA. It uses the existing seed-42, 1,000-question
subsets for each of ARC-Easy, ARC-Challenge, PIQA, MMLU and HellaSwag, retaining
source question IDs, prompts, scoring and per-call persistence. Other model sizes,
quantizers and bit settings are excluded. The raw calls and saved-data
comparisons belong to the separate adjusted cohort, not the original eager
cohort. The benchmark reuses the completed matched SDPA perplexity pair.

Host output folder:
`/workspace/five_model_quantization/smollm360_smoothquant_sdpa_full`.
Resolved configs, the single queue plan and its configuration-change callout:
`/workspace/anair14/smollm360_smoothquant_sdpa_full_20261214/`.
The output folder's `status.json` records each job outcome, and `tests.log` points
to each per-job log. The last stage calculates accuracy retention, perplexity and
the existing documented SLMQ_perf interpretation only after all accuracy jobs
succeed. Its result is not labelled as verified author-code reproduction.

The teammate's `QWEN15B_NUMERICAL_FAILURES.md` describes historical recovery:
invalid saved SmoothQuant weights are different from evaluation-time overflow,
and changing attention cannot repair an already-invalid checkpoint. Its report
explicitly predates confirmation of later GPU recovery. The authoritative
Qwen1.5B backup now contains 42 completed accuracy/perplexity jobs; its saved
SmoothQuant preparation configs use SDPA. Preserve the historical diagnostic,
but do not infer that the current rebuilt checkpoints remain invalid from it.

For a selected checkpoint, keep the disclosed evaluation policy fixed across
accuracy, perplexity and any future inference measurements, with a matched
baseline. Record each method's actual supported attention path rather than
bypassing quantized operators to force a backend name. Changing evaluation
settings does not retroactively change quantization/calibration settings or
justify relabelling historical quantization-cost measurements.
