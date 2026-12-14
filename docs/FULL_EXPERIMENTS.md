# Full experiments using saved checkpoints

`scripts/run_full_experiments.py` evaluates the five exact models recorded by
`quantize_five_models.py`. The existing directory is
`/workspace/five_model_quantization` (singular `model`). It reuses:

- `model_revisions.json` and `full_models/<model_key>/` for unquantized baselines;
- `cases/<model_key>/<variant>/config.yaml` for each actual recipe and loading dtype;
- `quantized/<model_key>/<variant>/checkpoint/` for native quantized checkpoints;
- saved quantization-cost CSVs and their environment sidecars;
- the existing pinned WikiText2 dataset, plus other compatible downloaded datasets.

No model weights are downloaded. Workers restore checkpoints directly; they never
call the `ensure()` path that can quantize missing artifacts. Missing/incomplete
checkpoints are reported, not regenerated. The original quantization folders and
measurements are not overwritten. New evaluation datasets are downloaded once
under the existing `datasets/` folder and reused on subsequent invocations.

## Default scope

For each of five models, run FP16 plus SmoothQuant/OmniQuant/SpinQuant W8A8/W4A8:
**35 model/variant cases and 275 jobs**, including saved-cost summaries.

| Experiment | Full-run defaults |
| --- | --- |
| ARC-Easy | All test questions |
| ARC-Challenge | All test questions |
| PIQA | All validation questions with available labels |
| MMLU | All test subjects/questions from the `all` subset |
| HellaSwag | All validation examples with available labels |
| WikiText2 perplexity | Full test corpus, disjoint 2048-token windows; drop the final incomplete window |
| Inference | Batch 1, length 128, 10 warmups, 100 measured fixed-input forwards; also save profiling call |
| Quantization cost | Summarize each existing CSV with its recorded repetition count; do not requantize |

Accuracy is zero-shot answer-choice likelihood using the repository's task-specific
prompts and preprocessing, with sum/per-character scoring. The context cap is
2048 tokens; long contexts follow the configured truncation policy. Inference
measures fixed-input forward throughput, not generated-token throughput.

Full mode removes the smoke record limits. It does not retroactively change the
saved checkpoints' calibration, optimization, dtype, or quantization repetition
count. This evaluates the artifacts you actually saved; it is not a claim of an
identical reproduction of all author protocols. Full accuracy evaluation can be
long, and logs/CSV records need additional disk space.

## Linux commands

From the repository root, preview checkpoint availability and all planned jobs:

```bash
bash scripts/run_full_experiments.sh /workspace/five_model_quantization --plan
```

Planning reads local configs/manifests but performs no network access, writes,
model loading, or GPU work. Missing checkpoints appear as unavailable cases.

Start the full run, detached so it survives SSH disconnection:

```bash
bash scripts/run_full_experiments.sh /workspace/five_model_quantization --live-logs
docker logs -f five-model-full-experiments
```

The wrapper uses `csci567-quantization:qwen-omni-fp32-buffers` by default.
Select a different existing image with:

```bash
FULL_EXPERIMENT_IMAGE=csci567-quantization \
  bash scripts/run_full_experiments.sh /workspace/five_model_quantization --live-logs
```

The wrapper mounts the runner/helper files, the acquisition config, and the
accuracy/subset configuration plumbing. No image rebuild is needed for these
changes. The image's quantizer implementations, patches, and `/opt` sources stay
intact so saved quantizer source fingerprints are not silently replaced.

Press Ctrl+C in `docker logs -f` to stop watching without stopping the detached job.
To stop the job itself, use `docker stop five-model-full-experiments`.

## Reusable 1,000-question accuracy subsets

`dataset_subset` in `src.pipeline_runner` creates the five subsets configured in
`configs/acquisition.yaml`: 1,000 questions each for ARC-Easy, ARC-Challenge, PIQA,
MMLU, and HellaSwag. The seed is 42; MMLU uses proportional subject stratification.
It preserves source question IDs, writes a `selection.json` manifest per dataset,
and verifies existing subsets before reusing them. Source datasets are unchanged.

Generate them once from the already-downloaded datasets, from the Linux repo root:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,source=$(pwd),target=/app,readonly" \
  --mount type=bind,source=/workspace/five_model_quantization,target=/data \
  --entrypoint python csci567-quantization:qwen-omni-fp32-buffers \
  -c 'from pathlib import Path; from src.pipeline_runner import PipelineRunner; from src.pipelines.dataset_subset import DatasetSubsetPipelineRunner; config = PipelineRunner.read_config(Path("/app/configs/acquisition.yaml")); config.top_level_path = Path("/data"); DatasetSubsetPipelineRunner(config).run()'
```

This step needs no GPU and writes `/workspace/five_model_quantization/datasets_subset`.
Only copy subsets from another computer when their source fingerprints match the
original dataset snapshot on this instance. Fresh downloads can have different
fingerprints despite using the same pinned revision. In that case, regenerate on
the instance with the command above; do not edit the manifests to bypass checks.

Preview or evaluate them using the same full experiment runner:

```bash
bash scripts/run_full_experiments.sh /workspace/five_model_quantization \
  --accuracy-subsets-root /data/datasets_subset --plan

bash scripts/run_full_experiments.sh /workspace/five_model_quantization \
  --accuracy-subsets-root /data/datasets_subset \
  --output-root /data/subset_experiments --live-logs

docker logs -f five-model-full-experiments
```

The subset option applies only to the five accuracy tasks. Full WikiText2 remains
in use for perplexity, inference, and saved-checkpoint calibration checks. Saved
models, quantization recipes, and cost records are reused unchanged. Before GPU
jobs start, the runner verifies each subset against its original saved source.

The default output with this option is `subset_experiments`, separate from full
evaluation results. Subset results use protocol `subset_saved_models_v1`; the root
and manifest hashes are locked in `protocol.json`. Changing subsets or mixing
full/subset runs in the same output root is rejected. Repeat the same command to
resume this subset run. These are sampled accuracy results, not full-dataset scores.

To run only accuracy and perplexity, add `--experiments accuracy perplexity`.
This omits inference jobs, saved quantization-cost summaries, and their composite
scores. `--models` preserves the order supplied on the command line. For example:

```bash
bash scripts/run_full_experiments.sh /workspace/five_model_quantization \
  --accuracy-subsets-root /data/datasets_subset \
  --output-root /data/quality_subset_experiments \
  --experiments accuracy perplexity \
  --models smollm2_17b qwen25_15b qwen25_05b smollm2_135m \
  --live-logs
```

These are SmolLM2-1.7B, Qwen2.5-1.5B, Qwen2.5-0.5B, and SmolLM2-135M;
the saved collection does not contain SmolLM-1.5B or Qwen-1.7B. With all seven
variants and five accuracy datasets selected, this schedules 28 model/variant
cases and 168 jobs. Full WikiText2 perplexity remains unchanged. Experiment
selection is locked per output root; use a new folder when changing it.

## Matching native quantizer sources

Native OmniQuant/SpinQuant manifests include exact patch/source identities. Use
the matching original image for older checkpoints and the FP32-buffer image for
the Qwen1.5B retries. The loader's checks remain enabled; this script does not
pretend that two different patch versions are interchangeable. A mismatch is
reported in the task log and other cases continue. Do not rebuild over your only
working old image until existing artifacts have been evaluated.

You can evaluate compatible subsets with different images, reusing the same
evaluation output directory. For example, assuming the original image supports
all older artifacts and the buffer image created the Qwen1.5B OmniQuant artifacts:

```bash
# Run these sequentially; wait for each container to finish.
FULL_EXPERIMENT_IMAGE=csci567-quantization \
  bash scripts/run_full_experiments.sh /workspace/five_model_quantization \
  --variants fp16 smoothquant_w8a8 smoothquant_w4a8 spinquant_w8a8 spinquant_w4a8 \
  --live-logs

FULL_EXPERIMENT_IMAGE=csci567-quantization \
  bash scripts/run_full_experiments.sh /workspace/five_model_quantization \
  --models smollm2_135m qwen25_05b smollm2_360m smollm2_17b \
  --variants omniquant_w8a8 omniquant_w4a8 --live-logs

FULL_EXPERIMENT_IMAGE=csci567-quantization:qwen-omni-fp32-buffers \
  bash scripts/run_full_experiments.sh /workspace/five_model_quantization \
  --models qwen25_15b --variants omniquant_w8a8 omniquant_w4a8 --live-logs
```

Each invocation updates combined tables/comparisons using all completed jobs in
the evaluation directory, including jobs from earlier compatible invocations.
Only one writer should run against an evaluation directory at a time. If your
checkpoints were created with other images, select those actual matching images;
the example tags are not a substitute for the manifests' recorded identities.

## Results and restart

```text
five_model_quantization/
  full_experiments/
    protocol.json
    evaluation_hardware.json
    summary.json
    cases/<model_key>/<variant>/
      accuracy_arc_easy/
      accuracy_arc_challenge/
      accuracy_piqa/
      accuracy_mmlu/
      accuracy_hellaswag/
      perplexity/
      inference/
      quantization_cost/          # quantized variants only
        config.yaml
        request.json
        pipeline.log
        summary.csv
        state.json
      # Evaluation jobs also save experiment.csv and environment sidecars.
    tables/
      accuracy.csv
      perplexity.csv
      inference.csv
      quantization_cost.csv
      slmq_perf.csv
      slmq_infer.csv
      slmq_quant.csv
    comparisons/
      status.json
      <model_key>/<variant>/...
      <model_key>/w8a8/...
      <model_key>/w4a8/...
```

Repeat the same command to skip completed tasks and resume incomplete raw CSVs
at the pipeline's saved call IDs. Every completed summary has a checksum. A job
request includes the checkpoint manifest, weight-file sizes/timestamps, and exact
evaluation configuration. Changed settings/inputs are rejected rather than mixed
into old results; choose a new `--output-root /data/full_experiments_v2` if needed.
Keep the `/data` mount stable between invocations. Do not write experiment output
over the original `cases`, `quantized`, `datasets`, or `full_models` directories.

The first GPU worker records the original environment in `evaluation_hardware.json`.
Changes to GPU model, memory capacity, compute capability, or Torch version still
require a new evaluation output root. A driver-only change logs a warning and
allows the job to resume; the original environment file is preserved.

Each GPU evaluation attempt appends a timestamped metadata snapshot to its task's
`hardware_history.jsonl`. The existing `experiment_environment.csv` sidecar records
the environments associated with actual model calls, including partial resumes.
Completed jobs are reused without relabelling their hardware. Combined raw tables
include a JSON `hardware_contexts` column derived from those sidecars (or the saved
quantization environment for quantization-cost results).

`summary.json` describes the latest invocation. Combined `tables/` include all
completed jobs accumulated in this evaluation root. A nonzero exit indicates a
missing checkpoint, failed dataset/task, or failed comparison. Failures do not
delete successful jobs. `--live-logs` streams worker output to Docker logs as well
as the per-job file; without it, starts/completions/errors remain in the main log.

## Comparisons and precision exclusions

The following describes the available execution policies. The default FP32
policy is not the authoritative Qwen1.5B accuracy cohort; that cohort uses the
opt-in FP16 policy below. See [the configuration audit](CONFIGURATION_AUDIT.md).

Qwen2.5-1.5B evaluation loads all variants directly in FP32 to avoid overflow in
eager FP16 attention. This includes the unquantized baseline, SmoothQuant, and
SpinQuant restores; the existing FP32 OmniQuant cases are unchanged. The `fp16`
variant key remains the baseline identifier for compatibility with saved jobs,
but it is not an FP16 evaluation for this model: `loading_dtype` and environment
metadata report the actual FP32 precision. The saved quantization recipe and
calibration are unchanged. Other models keep their recorded evaluation dtype.
NaN/Inf score validation remains enabled. FP32 increases evaluation memory use;
do not describe Qwen1.5B's measurements as FP16 performance.

An opt-in `--qwen15b-fp16` evaluation keeps Qwen1.5B weights and projections in
FP16. Baseline, SmoothQuant, and SpinQuant use SDPA attention; OmniQuant retains
its activation quantizers and computes attention Q/K products in FP32 before
returning attention probabilities to FP16. This avoids FP16 attention-score
overflow without converting the whole model to FP32. Use a new output root to
keep these measurements separate from earlier FP32 evaluations:

```bash
bash scripts/run_full_experiments.sh /workspace/five_model_quantization \
  --accuracy-subsets-root /data/datasets_subset \
  --output-root /data/accuracy_perplexity_subset_qwen15b_fp16 \
  --experiments accuracy perplexity --models qwen25_15b \
  --qwen15b-fp16 --live-logs
```

Use the existing subset directory if its name differs from `datasets_subset`.
The wrapper mounts the updated evaluation code, so no image rebuild is needed.
Quantizer patches, saved recipes, and checkpoint files are unchanged. A restored
checkpoint with NaN/Inf weights, including overflow during conversion to FP16,
is rejected explicitly; stable attention cannot repair those weights. Tiny CPU
regressions cover the overflow workaround. The saved Qwen1.5B FP16 evaluation
uses this opt-in policy; see [the configuration audit](CONFIGURATION_AUDIT.md)
for the authoritative result roots and differences between conditions.

Failed tasks already retry automatically on the next invocation, while completed
compatible tasks are skipped. If evaluation precision or a saved checkpoint has
changed, first manually move aside only the affected failed task folders under
`cases/`; their old requests and partial rows cannot be reused with a different
job identity. Then repeat the original command without any new retry option.
Keep the original subset root, experiment selection, and protocol lock intact.

The runner uses the existing benchmark implementations for quality retention
(`slmq_perf`, five accuracy tasks plus inverse PPL), inference (`slmq_infer`), and
separate W8A8/W4A8 quantization-cost cohorts (`slmq_quant`). Zero baseline accuracy
produces an explicit undefined value. Missing cohorts remain pending.

Raw tables retain each case's actual `loading_dtype`. An FP32 OmniQuant retry is
evaluated in FP32, not silently cast to FP16. Its normalized comparisons against
an FP16 baseline are explicitly excluded. Cost normalization also requires
matching calibration, loading dtype, repetition/protocol settings, and saved GPU
hardware metadata across the three methods within a model/width cohort. Missing
or incompatible context is reported in `comparisons/status.json`; raw measurements
are still available. An excluded score is not a fabricated zero or a failed model
experiment. Existing Stage 3 measurements retain their original hardware and
calibration conditions; full evaluation does not remeasure them.

Inference normalization additionally requires a single matching evaluation
environment for the baseline and quantized result, including driver version.
Mixed-driver, mismatched, or missing environments exclude that composite score
in `comparisons/status.json`; they do not stop the experiments. A stale aggregate
composite table is removed when no compatible scores remain. Raw results and
per-experiment summaries are retained. Quality comparisons retain the existing
protocol and dtype checks.

These quantizers save floating-point simulation artifacts, not packed-integer
deployments. Their measured latency, storage size, and GPU memory describe these
implementations; lower configured bit width does not establish integer speedups.

## Validation without model runs

```bash
python -m unittest scripts.check_full_experiments -v
```

These offline tests validate scope, saved-config reuse, direct restoration,
saved-cost summaries, restart safety, and comparison math. They do not establish
that the full GPU experiment has completed on your instance.

## SmolLM2-360M SmoothQuant perplexity sensitivity check

This is an optional, separately labelled sensitivity check, not a replacement
for the original failed evaluation. No default evaluation policy is changed.
The focused configs reuse the existing checkpoint and WikiText2 inputs. They
select only perplexity execution and its saved-data benchmark; they do not
download, calibrate, or regenerate weights. Run inside the pinned GPU image
with the project configs available and `/workspace/five_model_quantization`
mounted at `/data`:

```bash
python -m src.pipeline_runner --config configs/smollm360_perplexity_sdpa_baseline.yaml
python -m src.pipeline_runner --config configs/smollm360_perplexity_sdpa.yaml
```

The numerical workaround selects SDPA attention while retaining FP16 execution,
the W8A8 artifact/recipe, 2,048-token windows, and float32 log probabilities.
Use the matched SDPA baseline. Both configs write to fresh output roots and a
distinct protocol ID; earlier eager results are preserved. The paper does not
specify the attention backend, so disclose this execution-policy choice.

The observed eager failure first produced an infinite output in layer 30's MLP
down projection. The diagnostic FP32 dot product exceeded FP16 range; disabling
reduced-precision GEMM reductions did not resolve it. SDPA avoids that failure
on the validated corpus by changing upstream numerical execution, not by
expanding the MLP's FP16 range or altering its saved weights.

The opt-in full-input check runs both configs through the production pipeline
in a separate output directory and verifies every window, the benchmark
handoff, and an unchanged checkpoint SHA-256:

```bash
SMOLLM360_TEST_OUTPUT=/absolute/new/test_folder \
  python -m unittest scripts.check_smoothquant_sdpa -v
```

Without that variable, config/signature checks run locally. Set
`SMOOTHQUANT_TEST_ROOT` to the pinned patched source to include the tiny real
Llama FP16 restoration/SDPA regression. An output directory must be new; tests
never overwrite earlier results.

## Paper-reported degradation versus our numerical failure

Source: [SLMQuant, Sections 4.1, 5.1 and 6, Tables 1–2](https://arxiv.org/html/2511.13023v1).

The paper evaluates SmolLM-135M and Qwen2.5-0.5B; it does not report a 360M
experiment. Section 5.1 says “OmniQuant will crash under W4A8 setting,” but the
tables report finite WikiText perplexities of 448.82 and 1614.49, respectively.
We therefore interpret this wording as severe predictive-quality degradation;
it does not establish a runtime NaN/Inf failure. The authors attribute the
problem to LLM-oriented hyperparameters and clipping/distribution assumptions.
They report the degraded scores and recommend methods adapted to small models.
Section 4.1 says they use the original implementations' hyperparameters. The
paper does not document an FP32 fallback, SDPA switch, overflow recovery, or
learning-rate adjustment to resolve that issue.

Our separate observation concerns **SmolLM2-360M, SmoothQuant W8A8, FP16 eager
execution**, during WikiText2 perplexity evaluation. At the 2,048-token window
`tokens:49152:51200`, the first nonfinite output appeared in
`model.layers.30.mlp.down_proj`. A diagnostic FP32 dot product was
approximately -78,869, beyond FP16's finite range of +/-65,504. This establishes
an execution-precision overflow for this checkpoint/input, not that the model's
accuracy generally collapsed. Its saved checkpoint tensors were finite.
Disabling reduced-precision GEMM reductions did not resolve the failure.

The isolated SDPA sensitivity check completed all 148 windows for both the
matched FP16 baseline and the same saved W8A8 checkpoint, with perplexities
11.4724 and 11.6770. SDPA changes upstream numerical execution; it does not
increase FP16 range. Preserve the original failure and keep these results under
a distinct protocol rather than silently filling the missing original result.
Any adopted stabilization must be disclosed as our implementation adjustment,
not a remedy documented by the paper.

**Interpretation limit:** neither their reported 135M OmniQuant degradation nor
our 360M SmoothQuant overflow supports the statement that their model also
collapsed at 360M. The model checkpoint, quantizer, bit setting and failure type
differ. Qwen-specific precision/optimization adjustments must likewise be
recorded explicitly when comparing conditions.
