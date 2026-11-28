


# CSCI-567-Group-Project
CSCI-567-Project


Team members:
Shraddha Khanapur - skhanapu@usc.edu
Abishek Nair - naira@usc.edu
Tushar Agarwal - agarwalt@usc.edu
Tony Wu - tzwu@usc.edu


# Paper: SLMQuant: Benchmarking Small Language Model Quantization for Practical Deployment
The topic in our course this paper relates to is language modeling. This claim this paper makes is that quantization methods (for improved model efficiency) used for Large Language Models (LLMs) are not effective on Small Language Models (SLMs) due to differences in architecture. The paper introduces SLMQuant as a benchmark to evaluate the effectiveness of quantization on SLMs and applies it with three different quantization techniques on two different SLMs.

# How to run

while in the repo top level folder
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
bash scripts/run.sh --config configs/acquisition.yaml --modules model datasets verify
```

## Benchmarking milestone

Seven data-only calculators are implemented: accuracy, perplexity, inference,
quantization cost, SLMQ_perf, SLMQ_infer, and SLMQ_quant. One YAML config controls
paths, column mappings, and calculation settings. Stages exchange saved CSVs;
select stages with `bash scripts/run.sh --config configs/acquisition.yaml --modules accuracy`,
for example.

Local checks: `bash scripts/smoke_all.sh` runs all tests, Ruff, strict mypy, and
shell syntax checks. The Docker development target uses the same entry point.
Each calculator also has a `scripts/smoke_*.sh` check.
Accuracy, perplexity, and inference now produce observed per-call CSV rows (below).
Quantization, remaining experiments, and node GPU validation remain future work.
Paper interpretation differences are documented below.

## Full-checkpoint model loading

`HuggingFaceModelLoader` loads SmolLM and Qwen through the same AutoModel/Tokenizer
API and returns a typed bundle. `model_loading` in the single YAML specifies all
loading options. A null checkpoint path selects the downloaded full model for
`run.model`; an explicit path can select another full Hugging Face export. Full
fine-tuned exports need no separate loader, but no fine-tuning stage is added.
Adapters and the paper's quantized method checkpoints are not supported here.

`bash scripts/smoke_model_loading.sh` runs local SDK-mock tests without Torch or
weights. `bash scripts/run.sh --config configs/acquisition.yaml --modules model load`
downloads the selected checkpoint if absent, then loads it when the optional model
SDK dependencies are installed. `--modules load` alone expects saved directories
and raises if they are missing; it does not backtrack or repair downloads.

The example preserves FP16 baseline weights but selects CPU for a Mac load-only
check. Set `device: cuda:0` on the node. The paper used A800 GPUs; CPU loading is
not a reproduction of GPU performance. Attention backend and loader API options
are our explicit choices because the paper does not specify them. Loading sets
evaluation mode and performs no forward pass, generation, quantization, or
observation. The accuracy experiment below wraps its forward calls in observation.

### Model-loading dependencies and real smoke check

Local validation loaded pinned SmolLM-135M offline on CPU as FP16
(134,515,008 parameters; tokenizer vocabulary 49,152), through both the real
smoke check and production CLI. A tiny random Qwen2 architecture fixture also
passed the initial load-only check.

Later, manually launched M5 diagnostics loaded BOTH real SmolLM-135M and
Qwen2.5-0.5B as FP16 on `mps:0` and generated 48 tokens each. The full Qwen
checkpoint was pinned to `060db6499f32faf8b98477b0a26969ef7d8b9987`; its offline
reuse and fresh MPS reload also passed. These one-off diagnostics are not formal
experiments or paper benchmarks. Test weights, caches, and result CSVs were removed.

Install `environment/requirements-model-loading.txt` in a separate Python 3.11
environment. Torch 2.9.1, Transformers 4.44.2, and Accelerate 0.34.2 match the
notebook's spin311 stack. Benchmark/acquisition-only environments remain free of
Torch. Software versions live in requirement files and Docker, not runtime YAML.
The paper specifies FP16 and its model families, not this exact software stack.

```bash
pip install -r environment/requirements-model-loading.txt
# Download explicitly if necessary; the loader itself does not download:
bash scripts/run.sh --config configs/acquisition.yaml --modules model
# Inspect loaded device/dtype, evaluation mode, parameter count, and tokenizer:
bash scripts/smoke_model_loading.sh --real --config configs/acquisition.yaml
```

The same smoke script is intended for the node after changing the YAML device to
`cuda:0`. It performs no forward pass or generation. The local Mac CPU check
verifies loading only; CUDA kernels and method checkpoints still require their
own node tests. A full fine-tuned HF export, if ever needed, uses the same loader;
adapter-only and method-specific quantized artifacts do not.

The optional Docker target installs that stack, defaulting to CPU wheels:

```bash
docker build --target model_loading -t csci567-model-loading .
# CUDA 13.0 wheels matching the notebook; compatible host driver/toolkit required:
docker build --target model_loading \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 \
  -t csci567-model-loading-cuda .
```

It inherits the pipeline CLI entry point. Mount the configured saved models and
config, then pass `--config ... --modules load`. The real check is also available
by overriding the entry point with `--entrypoint python` and passing
`-m scripts.check_model_loading_real --config ...`. These images support plain
checkpoint loading and accuracy/perplexity experiments; they do not include the notebook's method repositories,
Hadamard build, or quantizer patches. The development image still runs the full
mock/benchmark suite without installing Torch. Docker image builds and CUDA
loading remain unverified on this Mac, where Docker/CUDA are unavailable.

### Branch target and remaining validation

The branch target is met: one YAML-driven loader for full Hugging Face
checkpoints, shared by SmolLM and Qwen, with pipeline path resolution, lazy SDK
imports, pinned optional dependencies, and local/node smoke entry points. All
69 local tests, Ruff, and strict mypy pass. Real SmolLM-135M CPU/MPS FP16 loading
and real Qwen2.5-0.5B MPS FP16 loading are verified, including short MPS generation
checks and the Qwen offline-reuse/fresh-reload check.

Not yet verified:

- Actual Docker image builds and execution of the CPU/CUDA container variants.
- NVIDIA/CUDA loading or generation on the compute node, including host-driver
  and container GPU compatibility. M5/MPS success does not establish CUDA support.
- The larger SmolLM checkpoint.
- Real fine-tuned full exports, other weight formats, and other dtype/device
  combinations; relevant option forwarding is mock-tested only.

Quantized method-checkpoint restoration, adapter loading, formal experiments,
and mandatory environment observation were outside the loading milestone's
scope. The experiment milestones below add execution and observation separately.

## First experiment: multiple-choice accuracy

The new `experiment_accuracy` stage runs one model/variant and reads the shared
saved dataset. The active example is ARC-Easy, test split. Each choice is one
teacher-forced likelihood call, not generated answer text. The experiment returns
one typed result; `EntryController` generates results, and `AccuracyPipelineRunner`
writes each score plus observations immediately using CSV, flush, and fsync.
The existing `accuracy` stage reads that same file for inexpensive calculations.
No intermediary dataset copy or handoff of experiment outputs in memory is needed.

All settings live under `experiments.accuracy.execution` in the single YAML:

- `record_limit: 1` processes one **pending question**, including all missing
  choices. Omit it or use `null` to process all pending questions. Completed
  questions do not consume the limit.
- `skip_completed_calls: true` reads stable `entry_id:choice:index` call IDs from
  the output CSV. Restarting skips saved calls and retries missing ones. False
  raises if the destination exists; it never overwrites results.
- Input column mappings identify question, choices, labels, answer, and optional
  question ID/category. With no ID column, the immutable source row ordinal is used.
  Output score columns share a YAML anchor with the accuracy benchmark mapping.
- Prompt, continuation prefix, tokenization, context cap/truncation, score dtype,
  and observation settings are explicit. Keep them fixed across compared runs.
  Change model/variant and output path for another run; each CSV belongs to one run.

A saved configuration/data fingerprint rejects changed scoring, model settings,
or dataset contents before further calls. It excludes the record limit, allowing
one-question smoke tests to expand to a full run. Saved model artifacts must remain
immutable: checkpoint contents are not hashed. Resume assumes one writer per file.
Malformed/truncated CSVs raise for inspection; there is no automatic repair or
silent loss of earlier calls. An interrupted call without a complete row is retried.

The configured ARC prompt (`Question: ...\nAnswer:`), leading continuation space,
and separate context/choice encoding follow the upstream
[OmniQuant ARC adapter](https://github.com/OpenGVLab/OmniQuant/blob/main/lm_eval/tasks/arc.py)
and [likelihood implementation](https://github.com/OpenGVLab/OmniQuant/blob/main/lm_eval/base.py).
Character normalization excludes the added leading space. The
[paper](https://arxiv.org/html/2511.13023v1) does not pin its evaluator revision or
complete prompt/few-shot settings: our zero-shot protocol and 2048-token input cap
are explicit choices, not a claim of exact reproduction. ARC-Challenge can reuse
this question format; the task-specific adapters below cover the other formats.

```bash
# SDK-free mocks, live persistence, interruption/resume, and static checks:
bash scripts/smoke_accuracy_experiment.sh
# With the optional model runtime installed: real tiny Qwen2 CPU forwards,
# known uniform-logit scores, resume, and production benchmark handoff:
bash scripts/smoke_accuracy_experiment.sh --tiny
# Node: set model_loading.device, paths, and record_limit: 1 in the YAML.
# Download missing inputs explicitly first (existing folders warn and skip):
bash scripts/run.sh --config configs/acquisition.yaml --modules model datasets
bash scripts/smoke_accuracy_experiment.sh --real --config configs/acquisition.yaml
# Compute metrics from the saved CSV, without a model:
bash scripts/run.sh --config configs/acquisition.yaml --modules accuracy
```

Validation: 78 local tests, Ruff lint/format, strict mypy, and shell syntax checks
pass. The real tiny CPU forward/oracle, resume, and benchmark handoff also pass.

The tiny check creates temporary zero-weight models and synthetic source questions,
then deletes its artifacts. It is a correctness test, not a model-accuracy result.
The Docker `model_loading` target includes the real smoke helper; override its
entry point with `python -m scripts.check_accuracy_experiment_real --config ...`
(using Docker's `--entrypoint python` before the image). A benchmark output that
already exists retains the existing warn-and-skip behavior; choose a new report
path when recalculating after more calls, or explicitly remove the old report.

Pretrained CPU FP16 checks also passed for SmolLM-135M and Qwen2.5-0.5B:
first invocation scored one ARC-Easy question, then a fresh offline process ran
only `experiment_accuracy` and added only question two. Earlier CSV bytes remained
unchanged, and benchmark-only processing accepted both questions. Keep this
repeatable regression available with saved-input YAMLs:

```bash
python -m scripts.check_accuracy_experiment_real --config YOUR_CONFIG.yaml --resume-check
```

This invokes the production CLI, uses temporary result/report CSVs, and retains
shared model/dataset inputs. It expects at least two questions and `record_limit: 1`.
It can download configured missing inputs explicitly through the acquisition stages.
Fast mocked interruption/partial-choice checks always run in `smoke_all.sh`;
pretrained checks are opt-in because they require weights and the model runtime.

CUDA forwards, CUDA observation APIs, container execution, and full-corpus pretrained
accuracy evaluation remain unverified. Local validation now includes tiny-model
oracles and pretrained CPU checks across all five tasks; these do not establish
paper or node performance. Other experiment milestones follow below.

### ARC-Challenge selection

ARC-Easy and ARC-Challenge share the same upstream question/choice format. Both
source definitions are pinned in the YAML. To run only ARC-Challenge, set
`experiments.accuracy.execution.dataset: arc_challenge`, choose a new `protocol_id`
and `output_file`, and select `run.modules: [experiment_accuracy]`. For acquisition
first, set `run.datasets: [arc_challenge]` and include the `datasets` stage explicitly.
`run.datasets` controls acquisition and preflight verification only; null means
all dataset definitions and an empty list means none. Each experiment still reads
its own configured saved dataset. No other accuracy task runs implicitly.

### PIQA selection

PIQA uses the same upstream `Question: {goal}\nAnswer:` prompt and scores the
text of `sol1` and `sol2`, each prefixed by a space. The YAML maps those two source
columns and the numeric `label`, using the labeled validation split. Select
`execution.dataset: piqa`, a distinct protocol/output, and `run.datasets: [piqa]`
when downloading. The pinned original Hub source requires its loading script
(`trust_remote_code: true`) with the notebook-era Datasets version. Without a
source ID column, stable source ordinals identify questions. Dataset/prompt
settings must match across compared model variants.

### MMLU selection

Select `execution.dataset: mmlu` and acquire only `run.datasets: [mmlu]` when needed.
The pinned `cais/mmlu` all-subject test split maps `subject` to category and uses
source ordinals for IDs. Its dataset-specific prompt explicitly formats A/B/C/D
choices in the context. Following the bundled
[Hendrycks adapter](https://github.com/OpenGVLab/OmniQuant/blob/main/lm_eval/tasks/hendrycks_test.py),
continuations are FULL choice texts with a leading space, not answer letters.
This distinction is protocol-specific and differs from other MMLU evaluators.
The example remains zero-shot; exact paper few-shot settings are unreported.
Set the existing benchmark aggregation to `macro` for equal subject weights or
`micro` for equal question weights, and keep that choice fixed across variants.
Prompt templates, choice display templates/separators, and display labels live in
the dataset's `prompt` config; changes reject incompatible resume before calls.

### HellaSwag selection

Select `execution.dataset: hellaswag` and `run.datasets: [hellaswag]` for acquisition.
The labeled validation split maps `ctx_a`, `ctx_b`, activity, endings, numeric-string
label, source `ind`, and category from YAML. `preprocessing: hellaswag` selects the
[upstream adapter](https://github.com/OpenGVLab/OmniQuant/blob/main/lm_eval/tasks/hellaswag.py):
combine ctx_a with capitalized ctx_b, prefix the activity, replace WikiHow title
markers, remove bracketed artifacts, and apply the original whitespace handling.
Choices receive the same cleanup; character normalization counts the cleaned
choice text. The dataset's prompt is simply the resulting context, without an
ARC question/answer wrapper. Keep `strip_choices: false` to preserve the upstream
cleanup order: bracket removal can leave whitespace after the initial strip.
All five paper accuracy tasks now have explicit saved-data mappings and appropriate
prompt/preprocessing behavior; source/evaluator/few-shot ambiguities remain the
README callouts above. Select one task by its execution dataset; other task configs
do not run or download implicitly.

## Second experiment: WikiText2 perplexity

`experiment_perplexity` reads the configured text column from the original saved
WikiText2 split. It preserves blank rows, joins them with the configured separator,
then tokenizes the complete corpus once on CPU. No copied dataset or corpus file
is written. Token windows are model-specific because tokenizers differ.

The experiment executes one disjoint window and returns a typed result. The
controller generates observed results; the pipeline saves each row with flush
and fsync. Each row contains summed natural-log NLL, actual target count, token
range, corpus token count, input counts, run signature, and start/end observations.
The existing data-only `perplexity` calculator reads this CSV independently.
Keep its `log_base: e` setting for these natural-log producer outputs.

Select only one stage directly in the single YAML with
`run.modules: [experiment_perplexity]`, then run
`python -m src.pipeline_runner --config configs/acquisition.yaml` without a
`--modules` flag. The CLI flag, when supplied, overrides the YAML list. Stage
selection never implicitly runs another experiment or the acquisition stages.

All execution settings are under `experiments.perplexity.execution`. The default
uses 2048-token disjoint windows, a double-newline separator, no added special
tokens, no KV cache, float32 log probabilities, and drops the final short window.
These window/join conventions follow upstream
[OmniQuant evaluation](https://github.com/OpenGVLab/OmniQuant/blob/main/main.py)
and [WikiText preprocessing](https://github.com/OpenGVLab/OmniQuant/blob/main/datautils.py).
The paper does not identify the exact evaluator revision or all tokenization
settings, so these remain explicit protocol choices. Tokenizer fast/slow behavior
comes from `model_loading.use_fast_tokenizer`, shared with accuracy.

A W-token window has W-1 predictable targets: its first token supplies context.
We save the true summed NLL and W-1 target count. The unused final forward input
is omitted; causal predictions and target coverage match scoring all W tokens
then discarding the final logit. Upstream multiplies mean loss by W and divides
by W again; for full equal-size windows the aggregate mean is the same. We do
not adopt its partial-run denominator behavior: a limited run reports only its
actually saved windows. `remainder: include` is an explicit extension for shorter
final windows; a singleton tail has no target and is skipped.

`record_limit: 1` means one pending token window per invocation. Omit it or set it
to null for all pending windows. IDs such as `tokens:0:2048` identify calls.
Restarting skips saved windows; a failed call without a saved row is retried.
Settings/data fingerprint checks and strict CSV checks are shared with accuracy.
Resume re-tokenizes the corpus with the saved tokenizer but loads no model weights
when all windows are complete. The corpus is joined/tokenized in memory; this is
intended for WikiText2, not an unbounded streaming corpus. No downloads occur
unless the acquisition stages are explicitly selected.

```bash
# Fast local regression, including failed-call retry and production CSV handoff:
bash scripts/smoke_perplexity_experiment.sh
# Actual tiny Qwen2 forwards with oracle PPL=vocabulary size; temporary outputs:
bash scripts/smoke_perplexity_experiment.sh --tiny
# Production CLI, first call (downloads only where missing):
python -m src.pipeline_runner --config configs/acquisition.yaml --modules model datasets experiment_perplexity
# Next invocation runs ONLY the experiment, advancing to the next pending window:
python -m src.pipeline_runner --config configs/acquisition.yaml --modules experiment_perplexity
# Data-only calculation, independently:
python -m src.pipeline_runner --config configs/acquisition.yaml --modules perplexity
# Repeatable real two-window resume regression with already-saved inputs:
bash scripts/smoke_perplexity_experiment.sh --real --config YOUR_CONFIG.yaml
```

The real regression uses temporary result/report files, checks unchanged prior
CSV bytes, mandatory observations, distinct consecutive window IDs, and benchmark
handoff. It needs at least two scoreable windows and `record_limit: 1`. Both tiny
checks share one zero-weight fixture; existing pretrained accuracy resume tests
remain available. The Docker model runtime includes both real checks and their
shared fixture. No new runtime dependency beyond the previous model stack is added.

Validation: 84 tests, Ruff lint/format, strict mypy, and shell checks pass.
Local validation includes real tiny-model forward/oracle tests for both experiment
paths and pretrained CPU FP16 tests on SmolLM-135M and Qwen2.5-0.5B with 128-token
smoke windows, including fresh offline experiment-only continuation. These short
windows are explicitly labeled test overrides, not the 2048-token research
protocol. Full-corpus results, CUDA kernels/observations, and Docker execution
remain unverified. No inference or quantization experiment is added here.

## Third experiment: fixed-input inference

Select only this experiment with `run.modules: [experiment_inference]` and run
`python -m src.pipeline_runner --config configs/acquisition.yaml`. Inputs are the
saved checkpoint and shared WikiText2 split; no acquisition or other experiment
is implicit. `experiments.inference.execution` controls all protocol settings.
The default preserves paper batch size 1, sequence length 128, 10 warmups, and
100 measured forward calls. Token offset, text separator, special-token policy,
KV-cache use, and weight-file patterns are our explicit choices. Benchmark shape
and iteration settings share YAML anchors with the producer.

One initial `profile` entry uses pinned Calflops 0.3.2 on the actual fixed input
and model. It makes one observed forward call and records MACs/FLOPs. Subsequent
entries each make one normal forward call; profile and warmup timings are excluded
from throughput. Input tensor construction, model loading, file operations, and
CSV saving are outside the timed normal forward. Device synchronization follows
the explicit observer setting; leave it enabled for GPU measurements.
Calflops 0.3.2 moves all keyword arguments as tensors, so profiling passes only
tensors and temporarily applies/restores the equivalent model cache setting.

The runner saves a typed result and mandatory observations after EVERY profile,
warmup, or measured call, with flush/fsync. Storage bytes count the configured
matched checkpoint files; parameter counts and MACs are separate actual model
measurements. Calflops counts theoretical operations supported by its hooks;
these are not hardware instruction counts or an assumed benefit from fewer bits.
CPU/MPS cannot supply a CUDA allocator peak: the GPU peak stays empty. The default
benchmark `require_gpu_memory: true` rejects missing GPU memory. Set it false only
for explicitly labeled CPU/MPS diagnostics; summaries retain an empty peak and
GPU-dependent composite calculations cannot use them.

`record_limit` limits pending MEASURED calls per invocation (null/omitted means
all). Profiling is saved once and reused. Every fresh process repeats its warmups
before any pending measured call, even when older warmups are already saved.
These repeated warmups have a new `session_id`; measured iteration IDs remain
stable. This prevents an interrupted/restarted run from timing a cold load as a
warmed model. The benchmark validates warmups per measurement session, reports
actual warmup counts, excludes warmup-only abandoned sessions from measured
statistics, and never repeats a saved measured call. Completed runs skip model
loading entirely. A changed configuration, data fingerprint, or artifact size
raises rather than mixing runs. Artifact bytes are not content-hashed.

```bash
bash scripts/smoke_inference_experiment.sh
bash scripts/smoke_inference_experiment.sh --tiny
# Configure a TWO-measurement smoke run, record_limit: 1, and saved inputs:
bash scripts/smoke_inference_experiment.sh --real --config YOUR_CONFIG.yaml
# Production collection and separate data-only summary:
python -m src.pipeline_runner --config configs/acquisition.yaml --modules experiment_inference
python -m src.pipeline_runner --config configs/acquisition.yaml --modules inference
```

Validation includes 89 fast tests, strict mypy, Ruff lint/format, and shell checks.
The real regression performs profiling, warms each fresh process, collects one
pending measurement per invocation, checks byte-preserving append and observations,
then benchmarks and verifies all-complete skip. The tiny check uses actual Qwen2
forward passes and actual Calflops. Pinned pretrained SmolLM-135M and Qwen2.5-0.5B also passed direct production
pipeline checks on CPU FP16: actual profiling, offline re-warmed continuation,
unchanged earlier CSV bytes, config-only stage selection, benchmark handoff,
and completed-run skip. These used one warmup per process and two measurements.
Short CPU smoke timings validate integration; they are not GPU performance evidence. CUDA observation/timing, Docker execution,
quantized-kernel profiler support, and the full paper 10/100 run remain unverified.

## Model and stage selection

The single YAML now defines three pinned full checkpoints: paper-size SmolLM-135M
and Qwen2.5-0.5B, plus our larger SmolLM-1.7B extension. Only `run.model` is loaded
or downloaded. The larger checkpoint is configured but has not been downloaded
or executed locally. Keep a separate result/artifact destination per model and
variant; mixed-run CSV appends are rejected. No bulk model loop is introduced.

`run.modules` is the stage selection, with `--modules` as an optional override.
For example, `[experiment_accuracy]`, `[experiment_perplexity]`, or
`[experiment_inference]` runs just that experiment against saved inputs.
`[accuracy, perplexity, inference]` calculates only saved-data summaries.
`run.datasets` independently limits explicit acquisition/preflight stages.
For accuracy, `experiments.accuracy.execution.dataset` selects one of the five
configured tasks. No stage silently downloads inputs or executes another task.
Add the `model` or `datasets` stage explicitly when those inputs are missing.

## Quantization-cost experiment

`experiment_quantization_cost` dispatches a real SmoothQuant adapter. OmniQuant
and SpinQuant still raise `NotImplementedError`; the dummy backend is never used.
Each repetition loads a fresh full baseline, reads the configured calibration
split/text column, filters blank/short records, and quantizes once. Pending limits,
CSV aliases, observation settings and output/artifact paths remain configurable.

SmoothQuant timing includes tokenization, activation calibration, smoothing and
fake-W8A8 conversion, with device synchronization at its boundaries. Full-model
loading, native artifact saving and later restoration are excluded. CUDA peak
allocated memory includes the resident baseline plus work during that interval;
CPU/MPS leave the peak empty. The outer observer covers the entire invocation,
including native saving, so its elapsed time has a different explicit scope.
These are our measurement boundaries, not a verified reproduction of unpublished
author code. Keep them fixed across methods before reporting cost ratios.

The pipeline owns calibration reads, native artifact I/O and result CSV writes.
The controller still yields one typed result with all observer readings per
completed invocation. CSV rows are flushed/fsynced. A failed invocation has no
completed row and retries from a fresh baseline. Completed repetitions skip model
loading. A native artifact without its cost row warns and stops; past cost cannot
be reconstructed. Do not overwrite or invent a measurement to fill that gap.

Automatic creation through `quantize` or a selected missing quantized path uses
the same cost experiment, observer and output CSV. It requires one repetition.
Explicit cost-only repetitions use separate `repetition_N` artifact folders.
Use separate result destinations when measuring independent repetitions rather
than reusing the automatic-creation CSV.

```bash
bash scripts/smoke_quantization_experiment.sh
# Select a FULL baseline (quantized_path: null) for explicit cost repetitions:
python -m src.pipeline_runner --config configs/acquisition.yaml --modules experiment_quantization_cost
# Calculate from saved measurements without loading a model:
python -m src.pipeline_runner --config configs/acquisition.yaml --modules quantization_cost
```

Future subprocess-based adapters must measure the process actually doing the
work and use the same shared runtime. Parent CUDA counters cannot substitute for
child counters. Actual CUDA/child-process behavior remains unvalidated locally.

## Configurable observation within each call

An experiment still yields one result per model call. The observer collects
start/end readings plus optional periodic readings **in memory for that call**,
then returns them with the result. The pipeline writes one complete flat CSV row
before starting the next call. There are no live callbacks, journals, standalone
observer stages, or per-timestamp result rows. An interrupted call can lose its
own unsaved result/readings; previously saved calls remain available for resume.

The shared `observer` YAML anchor controls the interval, selected metric groups,
missing-metric policy, metadata selection, and metadata output path. For example:

```yaml
sampling_interval_seconds: 1.0  # null = start/end only; any positive interval works
metrics: [cpu_usage, process_memory, process_cpu_time, process_threads, gpu_memory]
unavailable_metrics: record_null  # or error for required sensors
```

With a one-second interval, extra fields are `second_1_timestamp`,
`second_1_elapsed_seconds`, `second_1_process_rss_bytes`, etc. Other intervals use
`sample_1_*`, `sample_2_*`, etc. These are reading slots at a best-effort cadence;
use saved timestamps/monotonic elapsed seconds for actual timing, not the column
number. Short calls have start/end readings and CUDA's allocator peak without
waiting for another tick. No call duration or number of samples is assumed.
CUDA synchronization occurs at boundaries, never at each periodic reading.

**Current benchmark calculators intentionally ignore the extra periodic columns.**
They continue reading only their configured existing summary fields. Timestamped
observations are retained for diagnostics, checking anomalies, and future data-only
analysis. The per-call CPU summary uses its own whole-call counter; interval CPU
percentages remain separate. RSS/VMS readings are snapshots, not a claimed exact
CPU memory peak. CUDA tensor-memory peak comes from the allocator counter.

When a longer call needs more columns, the pipeline streams existing rows into
a same-directory temporary CSV, adds blank cells for older calls, writes the new
row, flushes/fsyncs, and atomically replaces the file. With an unchanged header,
it appends and flushes/fsyncs normally. Existing values are preserved, although
file bytes change when columns expand. One writer per output file is required.
A truncated append tail raises for inspection; no automatic repair or deletion
is attempted. Very long calls can create wide rows; choose a suitable interval.

Metric groups cover process CPU percentage/time, RSS/VMS, thread count, PyTorch
GPU allocation/reservation/peak and MPS driver allocation where available, plus
optional NVIDIA utilization, memory-I/O utilization, temperature, power in watts,
and SM clock in MHz. NVML device sensors are device-wide and use native sensor
averaging windows; faster polling does not create finer native measurements.
Unsupported selected readings are empty with reasons, or raise under `error`.
Unexpected sampling-worker errors propagate. `nvidia-ml-py` is pinned in the
optional model requirements and installed by the model Docker target; CPU/MPS
never invent NVIDIA readings.

A separate flat `<result-stem>_environment.csv` records one environment row per
execution, linked by `start_environment_id`/`end_environment_id`. Config selects
hardware, software, model and source metadata, package versions, and allowlisted
environment variables. Available fields include CPU/core/RAM/OS identity, GPU
name/UUID/VRAM/compute capability, NVIDIA driver/CUDA versions, Python/Torch and
requested library versions, Torch execution flags, actual model device/dtype,
Git revision/dirty status, RNG/precision/determinism flags, and the resolved YAML
config as a quoted scalar cell. `package_versions: all` records the installed
distribution inventory; an explicit list restricts it.
Missing metadata is listed explicitly. Runtime changes are recorded, not silently
inferred from the config hash; keep environments fixed for research comparisons.

For images without `.git`, stamp the declared source revision with Docker's
`--build-arg SOURCE_COMMIT="$(git rev-parse HEAD)"`, or set the metadata config's
`source_commit`. This is recorded separately from an observed checkout revision.
A changed observation protocol/schema requires a fresh output path; older
boundary-only results are not silently rewritten into the new measurement protocol.

Run `bash scripts/smoke_observation.sh` for the observer-specific regression,
and `bash scripts/smoke_all.sh` for the whole SDK-free suite. NVIDIA/MPS sensor
branches are mocked locally; actual CUDA/driver/container validation still needs
the node. Sampling can perturb measurements: keep settings matched across models,
and use boundary-only mode when intentionally measuring monitoring overhead.

### Validation still pending before research runs

- Real NVIDIA execution: model loading/generation, CUDA synchronization and
  allocator peaks, NVML utilization/memory-I/O/temperature/power/clock readings,
  and GPU identity/driver metadata. Local sensor tests use mocks.
- The new periodic observer on a real Apple MPS GPU. Earlier manual MPS model
  loading/generation checks do not validate this observer update.
- Docker installation, image builds, and execution on the target Linux/GPU node,
  including compatibility with its NVIDIA driver and container runtime.
- Full datasets, the paper's full inference warmup/measurement counts, long
  collection runs, and the configured larger SmolLM-1.7B checkpoint. Current real
  production-pipeline checks use small SmolLM-135M/Qwen2.5-0.5B CPU FP16 inputs.
- All three methods now have production CPU accuracy-evaluation pipelines and
  native restoration. Their NVIDIA/CUDA and Docker validation remains pending.

The current milestone passed 111 tests, Ruff, and strict mypy. Real small-model
CPU runs checked accuracy, perplexity, inference, continuation, saved-data
benchmark handoff, and periodic observation, including a one-second Qwen run.
These checks establish integration behavior, not research performance results.
Periodic fields remain diagnostic data; current benchmarks do not consume them.

The pre-merge end-to-end recheck passed all 14 CPU FP16 cases: both pretrained
models against ARC-Easy, ARC-Challenge, PIQA, MMLU, HellaSwag, WikiText2 perplexity,
and inference. Production CLI runs reused saved inputs, collected one pending
question/window/measurement at a time, resumed offline without changing earlier
values, and handed the saved CSVs to their benchmark stages. Accuracy used two
real source questions per dataset; perplexity used two 128-token windows;
inference used one warmup per process and two measured iterations. Accuracy and
inference also passed completed-run model-load skipping. Periodic fields and
environment links were checked in every case. This recheck used 10 ms sampling
to exercise header growth; the separate one-second Qwen check is described above.

## Architecture

The following diagram translates the Excalidraw architecture into Mermaid.
Experiment and benchmark groups represent interchangeable implementations.

```mermaid
flowchart TD
    M[Models] --> Q[Quantization]
    M --> R[Model Runner]
    Q --> R

    subgraph EXP[Experiments]
        direction LR
        E1[Experiment 1]
        E2[Experiment 2]
        E3[Experiment 3]
    end

    R --> EXP
    D[Data] --> EXP
    O[Environment Observer] -. measurements .-> EXP
    EXP --> REC[Run Records]

    subgraph BENCH[Benchmarks]
        direction LR
        B1[Benchmark 1]
        B2[Benchmark 2]
        B3[Benchmark 3]
    end

    REC --> BENCH
    BENCH --> OUT[Evaluation Results]
```

## Implementation Overview

The framework separates its responsibilities into modules with common base
interfaces. Each module can be run independently or passed to the controller.

| Component | Responsibility |
| --- | --- |
| `BaseQuantizer` | Quantizes a loaded model and returns its saved location. |
| `BaseModelRunner` | Runs inference and returns a `ModelOutput` containing the response and token usage. |
| `BaseObserver` | Collects timestamped CPU, memory, and optional GPU measurements between `start()` and `stop()`. |
| `BaseExperiment` | Defines how a model runs against one benchmark entry and yields the result. |
| `BaseBenchmark` | Calculates scores from supplied results and any required reference data, independently of model execution. |
| `Controller` | Selects implementations, coordinates execution and observation, and attaches run IDs. Model/data loading and result saving will also be handled here. |

### Selecting Implementations

Factory menus map names to implementations, such as
`"dummy": DummyObserver()`. The controller receives these menus and selects
the requested quantizer, runner, experiment, or benchmark by name. The observer
is passed directly to the controller.

An experiment run means one model invocation against one benchmark entry.
Generators allow results to be consumed individually. The same experiment
implementation can be reused for different entries when its execution logic
is the same.

### Run Records and Measurements

Every actual accuracy/perplexity/inference model call captures mandatory start/end environment
observations through `EnvironmentObserver`. The pipeline flattens these samples
into the same CSV row as the typed score. CPU process RSS/time/threads and
available device allocation counters are recorded. CUDA exposes allocated,
reserved, and peak allocated bytes; MPS exposes current and driver allocation,
with peak left empty. Optional NVML groups collect device utilization and sensor
readings where supported; unavailable values remain empty with reasons. These are
start/end and optional periodic snapshots, not a CPU peak-memory measurement.
Their per-call histories are flattened into the same result row, as described above.
Device synchronization and CUDA peak reset are explicit YAML settings.
Benchmarks only read saved measurements.

The original dummy controller example below illustrates its in-memory shape;
the production accuracy path uses stable `call_id` values and CSV serialization.

Each yielded experiment result receives one unique `run_id`. All observer
measurements collected during that run are attached to the same record:

```python
{
    "output": "dummy_output_0",
    "run_id": "a620d71c-0288-4372-a263-0c572232597b",
    "environment_metrics": {
        datetime(2026, 10, 29, 12, 0, 0): EnvironmentMetrics(
            cpu_usage=10.0, memory_usage=1000.0, gpu_usage=20.0
        ),
        datetime(2026, 10, 29, 12, 0, 1): EnvironmentMetrics(
            cpu_usage=15.0, memory_usage=1050.0, gpu_usage=30.0
        ),
        # Additional timestamped measurements from the same run.
    },
}
```

One output with five observer readings produces **one result record containing
five measurements**, all associated with the same run ID. The controller
attaches however many measurements the observer returns.

**Note:** This example belongs to the legacy dummy flow. Production accuracy
uses one CSV row per choice call, including its start/end timestamps and metrics.

### Current Status

The production CLI supports real checkpoint acquisition/loading, shared datasets,
per-call experiments/observations, native quantized artifacts and seven saved-data
benchmark calculators. SmoothQuant, SpinQuant CPU and OmniQuant CPU passed fresh
SmolLM-135M end-to-end runs at W8A8 and W4A8. The one-config six-case preset is
`configs/all_quantizers_cpu_smoke.yaml`; each case runs independently and retains
its artifacts and CSVs. CPU checks use 2–3 records, not paper-scale data. NVIDIA,
MPS, Docker execution and larger quantized runs remain pending. Qwen CPU validation
is documented at the end of this README.

### Model Links

SmolLM-135M: https://huggingface.co/HuggingFaceTB/SmolLM-135M

QWen2.5-0.5B: https://huggingface.co/Qwen/Qwen2.5-0.5B

### Dataset Links

MMLU: https://www.kaggle.com/datasets/peiyuanliu2001/mmlu-dataset

ARC-Easy / ARC-Challenge: https://huggingface.co/datasets/allenai/ai2_arc

PIQA: https://huggingface.co/datasets/ybisk/piqa

HellaSwag: https://deepeval.com/docs/benchmarks-hellaswag

WikiText2: https://huggingface.co/datasets/mindchain/wikitext2

### Metrics

Track 1 - Compression Performance
- Accuracy Scores (MMLU, Arc-c, PIQA, Arc-e, HellSwag datasets)
- Perplexity Scores (WikiText2 dataset)
  
Track 2 - Inference Performance
- Peak GPU Memory Consumption - use ```torch.cuda.max_memory_allocated()``` after inference
- Model storage footprint (Memory size of model) - can estimate using parameter count from ```calculate_flops()``` from ```calflops``` (multiply by parameter size)
- Inference throughput
  - MACs - use ```calculate_flops()``` from ```calflops``` on the model on some fixed sequence from WikiText2 dataset
  - Set batch size to 1 and sequence length to 128
  - Average 100 iterations after 10 warmup runs
    
Track 3 - Quantization Consumption
- Compression time (include calibration and fine tuning parts of quantization)
- Peak GPU Memory Consumption - use ```torch.cuda.max_memory_allocated()``` after quantization





## Acquisition module

Model and dataset acquisition are separate classes: `ModelDownloader` and
`DatasetDownloader`. These are new helpers, not subclasses of the experiment
interfaces. `base.py`, the controller, and the existing factory implementations
are unchanged. The original dummy demo is retained as `DummyPipelineRunner.run()` in
`src/dummy_pipeline_runner.py`.

`PipelineRunner` reads YAML using PyYAML and constructs
`TopLevelConfig(**yaml_dict)`. It selects one model, checks the destination,
logs a warning and skips an existing output, or calls the downloader. The dataset
downloader returns the dataset; the runner saves it once in the shared dataset
folder. Later experiments load from that folder instead of copying the input.
There is no backward dependency resolution or catch-and-continue behavior.

`configs/acquisition.yaml` defines three pinned model checkpoints and all six
shared datasets with experiment-specific mappings. `run.model`, `run.datasets`,
and `run.modules` independently select model, explicit acquisition inputs, and
stages. Execution settings are included; algorithm-specific quantizer settings
will arrive with their backend implementations.

### Column mappings

Each accuracy dataset specifies its split and question, choices, answer, and
optional choice-label columns. Nested names such as `choices.text` are supported.
PIQA's separate `sol1`/`sol2` fields are also supported. Perplexity and inference
specify their text column. Preflight verifies one row per configured input; future
experiment implementations must validate each entry before its model call.

### Commands

```bash
# Download one selected full model and the shared datasets, then check inputs.
bash scripts/run.sh --config configs/acquisition.yaml --modules model datasets verify

# Work only with datasets; do not download a model.
bash scripts/run.sh --config configs/acquisition.yaml --modules datasets verify

# CPU smoke test and static checks, in an isolated environment.
pip install -r requirement-dev.txt
bash scripts/smoke_acquisition.sh
```

The smoke test uses a tiny local dataset and mocks only model transfer. It checks
local save/load, reuse without another download, column validation, and the CLI.
It does not download a real model or allocate a GPU. It has passed on macOS under
Python 3.11, along with Ruff lint/format and strict mypy.

### Docker and notebook compatibility

```bash
docker build --target development -t slm-acquisition-check .
docker run --rm slm-acquisition-check

docker build --target acquisition -t slm-acquisition .
mkdir -p work/data
docker run --rm -v "$PWD/work/data:/app/work/data" slm-acquisition \
  --config configs/acquisition.yaml --modules model datasets verify
```

The acquisition target is CPU-only. Python 3.11 and Datasets 2.20.0 follow the
notebook's isolated environment; additional acquisition dependency pins are our
choices. The notebook GPU pins are recorded in
`environment/notebook-gpu-constraints.txt`. CUDA, Transformers, the Hadamard
extension, and upstream patches belong to the later quantization image; this
image does not claim to reproduce that GPU environment. Docker is unavailable
on the development Mac, so the Docker build and Linux runtime remain unverified.
The base image and transitive packages are not yet fully locked.

Existence checks deliberately mean destination-folder existence. An interrupted
partial acquisition can leave a folder that must be removed before retrying.
The later per-call result-skipping behavior is not implemented in this module.

### Reproduction scope

This project follows SLMQuant's evaluation framework. Where the paper leaves
implementation details unspecified, we make explicit choices and document them
in configuration and run metadata. Results reflect our stated setup and are not
claimed to exactly reproduce the paper's tables. The active download-check config pins the source revisions and enables only
SmolLM-135M and WikiText2. Other source definitions are commented out.


## Docker setup

```bash
# Detect macOS/Linux and CPU architecture; install Docker if missing.
bash setup.sh

# Inspect Docker availability without installing anything or running a container.
bash setup.sh --check

# Safe smoke checks for the setup script; no Docker installation takes place.
bash scripts/smoke_setup.sh
```

On macOS, setup installs Docker Desktop from Docker's official installer, opens
it, and waits for first-run setup. Finish the agreement/setup window yourself.
Docker Desktop is free for educational use:
https://docs.docker.com/subscription-billing/desktop-license/

On supported Linux distributions (Ubuntu, Debian, Fedora, CentOS, RHEL), setup
uses Docker's official development installer and starts Docker Engine. This
requires administrator access. Existing Docker installations are reused; user
groups are not modified. If access requires it, the script uses `sudo docker`
and tells you to use that prefix afterward. Unsupported/managed hosts receive
an explicit error instead of a guessed installation.

Normal setup verifies Docker with `hello-world`. It does not build the project,
install Python packages, download datasets/models, or configure GPUs. The setup
script has passed Bash syntax checks and five fixture-based smoke checks; a real
Docker installation has not been executed as part of development.

For slow Desktop startup, optional environment variables
`DOCKER_START_TIMEOUT_SECONDS` and `DOCKER_POLL_INTERVAL_SECONDS` control the wait.


### Small real download check

The active acquisition config currently enables only SmolLM-135M and
WikiText2 (`wikitext-2-raw-v1`). Other models, datasets, and their accuracy
input mappings are commented out. `allow_patterns` selects the model checkpoint
and tokenizer files; it avoids downloading additional ONNX model variants.
Artifacts are stored in the ignored `work/data/` directory.

Real acquisition was verified locally with Python 3.11: SmolLM-135M's
538,090,408-byte safetensors checkpoint matched the Hub SHA-256, and WikiText2
saved/loaded all three splits (36,718 train / 3,760 validation / 4,358 test rows).
An offline rerun warned and skipped both downloads, then passed input preflight.
No model inference was performed.


## Python class organization

`PipelineCLI` parses command-line arguments and supplies the two downloader
instances to `PipelineRunner`. The runner owns acquisition orchestration and
configuration/dataset file I/O. `AccuracyInputValidator` and `TextInputValidator`
keep input checks with their experiment-specific configuration. `PathUtils` and
`RowUtils` in `src/utils.py` provide reusable path and row helpers. There are no
module-level Python functions; utility methods are static methods, and exceptions
continue to propagate. No downloader base classes or generic service registry
were introduced.

Research settings belong in YAML, not fixed values or special cases in Python.
The research configuration should match the paper wherever its protocol is
specified. Unspecified choices and deliberately smaller smoke-test settings
must be identified explicitly; they are not corrections to the paper's method.


## Commit messages

Use a specific one-line subject, a blank line, then a brief description of what
changed and how it was verified. Name the affected components so the history is
useful when tracing behavior or reverting a change.


## Accuracy benchmarking from saved data

Accuracy is the first implemented benchmark. The production `AccuracyBenchmark`
implements the existing `BaseBenchmark` generator interface and is registered in
`benchmark_menu`. It has no file I/O, model loading, or network operations. The
same calculator handles mock records in local tests and saved scores from actual
experiments. No separate dummy calculator exists. Additional implemented
calculators and remaining work are listed below.

```bash
# Local fixture-based test, using the real calculator and CLI.
bash scripts/smoke_accuracy.sh

# Score saved output files selected by the benchmarks section of the SAME YAML.
bash scripts/run.sh --config configs/acquisition.yaml --modules accuracy
```

`benchmarks.input_path` and `benchmarks.output_path` resolve under the configured
`top_level_path`. Experiment records and benchmark results use CSV only.
The pipeline runner reads/writes files, while the benchmark only calculates. Existing outputs warn and skip when `skip_existing_outputs` is true;
otherwise they raise. One TopLevelConfig is loaded from the single YAML for all selected stages.
Only the requested stage runs. Benchmark-only execution
imports no Torch, Transformers, Hugging Face Hub, or Datasets SDKs.

### Saved accuracy-call contract

Each CSV row is one scored choice call. Every input field has a logical role
mapped to its source header by `benchmarks.accuracy.columns`; no source column
name or position is assumed by the calculator. The current mapping includes:

```yaml
columns:
  model: model
  variant: variant
  dataset: dataset
  split: split
  protocol_id: protocol_id
  call_id: call_id
  entry_id: entry_id
  category: category
  choice_index: choice_index
  choice_count: choice_count
  reference_choice: reference_choice
  log_probability_sum: choice_logprob
  scored_tokens: continuation_token_count
  choice_characters: choice_character_count
```

The left-hand names describe meanings used by typed Python records. The
right-hand names are the actual CSV headers, configurable for the producer's
output. The reader checks the header once, then Pydantic validates each mapped
row. Renaming/reordering all source columns is covered by the CLI smoke test.

- Model/variant/dataset/split/protocol identify comparable runs.
- Call IDs identify calls within a run; entry IDs link choices of a question.
- Category identifies the subject/group for macro accuracy; explicitly provide
  a common category such as `all` for datasets without categories.
- Choice indices and reference answers are zero-based; choice count detects
  incomplete questions.
- The score is the finite summed log probability of the continuation.
- Token count covers the scored continuation, not the prompt.
- Character count is Python `len()` of the processed choice text, excluding the
  extra leading space added to the model request by the reference evaluator.

Actual experiments will write CSV in this same configurable contract. The
committed `tests/fixtures/accuracy.csv` is synthetic saved-output data, not a
scientific result. Additional measurement columns can coexist with the required
ones. Configuration remains YAML; native model checkpoints and downloaded source
datasets retain their own formats.

### Configurable scoring choices

Scoring settings live under `benchmarks.accuracy.params`. `sum` selects the
largest summed log probability. `per_token` divides by the scored-token count;
`per_character` divides by the processed choice's character count. `tie_break`
selects the lowest index (`first`), highest index (`last`), or raises (`error`).
`micro` weights questions equally; `macro` weights category accuracies equally.
`score_scale` controls reported units: 100 gives percentages. Raw accuracy and
retention remain fractions. All choices are explicit YAML values.

Source distinction: OmniQuant's bundled `MultipleChoiceTask` reports raw `acc`
and character-normalized `acc_norm`, using `len(choice_text)` rather than tokens:
https://github.com/OpenGVLab/OmniQuant/blob/main/lm_eval/base.py#L593
The example config reports `sum` and `per_character`; token normalization is an
additional configurable option. SLMQuant does not identify its exact evaluator
revision or which accuracy column it reports, so this is not proof of its exact
pipeline. The mock tests deliberately distinguish character and token counts.

When `baseline_variant` is set, retention is variant accuracy / baseline accuracy
for the same model, dataset, split, protocol, and scoring rule. Baseline rows have
blank/null retention. Baseline and variant must contain matching entry IDs,
reference answers, choice counts, and categories. A zero baseline makes retention
undefined and raises; set baseline_variant to null to calculate unpaired accuracy.
Incomplete choices, duplicate calls, inconsistent question metadata, invalid
indices, and invalid scores/token counts also raise rather than being repaired.

The paper reports task accuracy but does not fully specify continuation scoring,
tie-breaking, or subject aggregation. These choices remain explicit in YAML;
this module does not silently substitute an interpretation of its composite score.
For meaningful comparisons, protocol_id must identify the actual evaluation setup
(prompt/few-shot choices, tokenization, truncation, and other relevant settings).


To inspect a sample CSV locally, copy only the synthetic saved-call fixture and
invoke the production accuracy stage:

```bash
mkdir -p work/data/results
cp tests/fixtures/accuracy.csv work/data/results/accuracy.csv
bash scripts/run.sh --config configs/acquisition.yaml --modules accuracy
# Output: work/data/benchmarks/accuracy.csv
```

For these synthetic records, FP16 accuracy is 100% under all supported rules.
The other variant scores 50% under the configured sum/character rules and 100%
under optional token normalization.
This deliberately exercises the scoring choice; it is not a model-quality claim.


### Remaining paper benchmark checklist

Implement and test these incrementally, with one focused experiment commit at a
time:

- [x] Accuracy calculations shared by MMLU, ARC-Easy, ARC-Challenge, PIQA, and
  HellaSwag. Each task still needs its actual saved experiment outputs.
- [x] WikiText2 perplexity calculator from saved per-window losses and counts.
  Actual model scoring remains to be implemented.
- [x] Inference throughput/timing, peak GPU memory, model storage, parameter count,
  and MAC reports from saved call measurements. Actual GPU measurement remains
  to be implemented.
- [x] Quantization time and peak GPU memory reports from saved observations.
  Actual quantization and observation remain future execution work.
- [x] SLMQ_perf from saved accuracy and optional perplexity summaries, with explicit
  formula and metric-selection interpretation.
- [x] SLMQ_infer from saved inference summaries, with explicit TPS/inverse-MAC
  interpretation and cohort aggregation settings.
- [x] SLMQ_quant from saved cost summaries, with explicit reference cohorts,
  normalization scope, and aggregation settings.

A completed calculator is not evidence that the corresponding model experiment
has been run. Mock fixtures validate calculations only.


### Perplexity from saved experiment outputs

Run the CPU-only smoke test with `bash scripts/smoke_perplexity.sh`. It uses the
production factory, typed records, CSV reader/writer, and CLI; no LLM is loaded.
To inspect its synthetic example manually:

```bash
mkdir -p work/data/results
cp tests/fixtures/perplexity.csv work/data/results/perplexity.csv
bash scripts/run.sh --config configs/acquisition.yaml --modules perplexity
# Output: work/data/benchmarks/perplexity.csv
# With BOTH saved input CSVs available, select both calculators:
bash scripts/run.sh --config configs/acquisition.yaml --modules accuracy perplexity
```

`benchmarks.perplexity` declares input files, output file, every source column
mapping, and calculation parameters in the same YAML config. Each benchmark block
can be `null` when unused; requesting that module then raises a configuration error.
Existing outputs warn and skip when `skip_existing_outputs` is true; otherwise
existing outputs raise. Calculators do not open files or call models.

The experiment producer must save **one row per text-window scoring call** with:

```csv
model,variant,dataset,split,protocol_id,call_id,entry_id,nll_sum,target_token_count
smollm135m,fp16,wikitext2,test,synthetic_windows_v1,window:0,window_0,2,2
smollm135m,fp16,wikitext2,test,synthetic_windows_v1,window:1,window_1,12,6
```

These header names are examples, all mapped in YAML. `nll_sum` is the **summed**
negative log likelihood over scored target tokens, not mean loss or perplexity.
`target_token_count` excludes masked/padding targets and unscored context. For a
shifted causal loss this is the number of actual predicted targets, not the input
sequence length. `entry_id` identifies the text window; IDs must be unique within
one model/variant/dataset/split/protocol. Additional measurements may be saved in
extra columns. Different run identities are summarized independently, including
when supplied in separate files. This is our storage interface, not a format
prescribed by the paper.

For `aggregation: token_weighted`, compute total NLL / total scored targets, then
exponentiate. The example gives `exp(14/8) = 5.754602676…`. The second synthetic
variant gives `exp(22/8) = 15.642631884…`. The output reports run identity, log
base, aggregation, window count, scored-token count, total NLL, mean NLL, and
perplexity. Those counts describe the supplied records; they do not certify a
complete dataset evaluation. Duplicate calls/windows, invalid counts, negative
or nonfinite losses, and numeric overflow raise without dropping records.

`log_base: e` expects natural-log losses, as produced by PyTorch cross-entropy;
`'2'` expects losses already measured in bits and uses base-two exponentiation.
Changing this flag does not convert the saved losses. `mean_window` instead
averages window mean losses before exponentiating (not window perplexities).
For unequal target counts it differs from the configured corpus reduction.

Source distinction: [SLMQuant](https://arxiv.org/html/2511.13023v1) reports WikiText2
perplexity without specifying the exact window/stride/remainder policy. The
[upstream OmniQuant evaluator](https://github.com/OpenGVLab/OmniQuant/blob/main/main.py#L107-L135)
uses fixed-size nonoverlapping windows, shifted targets, mean cross-entropy times
sequence length, then divides by the full window count times sequence length.
For a complete evaluation with equal target counts this gives the same result
as either reduction here. Its limited-loop denominator should not be inferred
as our policy for partial saved records. We do not claim to reproduce an
unidentified SLMQuant evaluator revision. When building the experiment producer,
window length, stride, remainder handling, masking, tokenizer revision, and loss
units must be explicit and represented by `protocol_id`; do not silently mix
records from different evaluation setups. This module only summarizes saved
measurements and does not choose tokenization or construct windows.


### Inference benchmarking from saved calls

Run `bash scripts/smoke_inference.sh` locally. It exercises the production
calculator and CLI on synthetic CSV measurements without a model or GPU. The
same reader and calculation classes will consume the actual experiment outputs.
The production stage is selected with:

```bash
bash scripts/run.sh --config configs/acquisition.yaml --modules inference
# Select any combination when the corresponding saved inputs are available:
bash scripts/run.sh --config configs/acquisition.yaml --modules accuracy perplexity inference
```

The SAME YAML contains `benchmarks.inference.input_files`, `output_file`, every
source-column mapping under `columns`, and all protocol/summary choices under
`params`. No research setting is supplied by a Python default:

```yaml
params:
  batch_size: 1
  sequence_length: 128
  warmup_iterations: 10
  measured_iterations: 100
  require_fixed_input: true
  require_complete_run: true
  throughput_aggregation: mean_iteration
```

[Paper section 4.2](https://arxiv.org/html/2511.13023v1#S4.SS2) uses the fixed
WikiText2 input and shape/count settings above. `mean_iteration` is our explicit
reading of its description of averaged tokens/s. We also report
`total_tokens_over_time`: total measured tokens / total measured seconds. These
are different statistics; the latter can instead be selected as the primary
`tokens_per_second` via `throughput_aggregation`. Warm-ups contribute to neither
throughput, latency summaries, nor reported measured peak memory.

One CSV row represents one forward call, including warm-ups. The required
logical fields are the shared run identity plus:

| Field | Saved meaning |
| --- | --- |
| `call_id` | Unique call ID within a model/variant/dataset/split/protocol. |
| `entry_id` | Input-window identity; repeats when reusing the fixed input. |
| `phase` | `warmup` or `measured`. |
| `iteration` | Zero-based index **within its phase**. |
| `batch_size`, `sequence_length` | Actual input shape, checked against YAML. |
| `processed_tokens` | Input tokens processed by this forward call; must equal the configured batch size times sequence length. |
| `elapsed_seconds` | Positive finite elapsed seconds for this call. |
| `peak_gpu_memory_bytes` | Call-scoped GPU peak memory, in bytes. |
| `model_storage_bytes` | Stored model-artifact bytes, repeated as run metadata. |
| `model_parameters` | Parameter count, kept separately from stored bytes. |
| `macs` | Multiply-accumulate operation count for one call of this shape. |

Physical header names remain YAML driven, including timings, sizes, IDs, phases,
and iteration indices. The producer must supply values in the stated units;
column mapping does not convert milliseconds into seconds or MB into bytes.
Extra measurement columns may coexist with these. Different model runs may be
saved in separate files and supplied together; their summaries stay separate.

`require_complete_run: true` checks both configured phase counts. With `false`,
a partial run may be summarized, with actual/expected counts and `complete_run`
in the output. Each supplied phase must still be a contiguous prefix starting at
zero, with no duplicates or extra iterations; at least one measured call is
required. `require_fixed_input: false` permits different input-window IDs while
retaining the configured input shape. These policy changes describe a different
protocol and should use a different `protocol_id`. Invalid measurements,
duplicate calls, or inconsistent storage/parameter/MAC metadata raise. No records
are silently repaired or dropped.

The summary also saves total tokens/time, mean/median/min/max latency, population
latency standard deviation, both throughput statistics, the maximum measured GPU
peak, stored bytes, parameter count, and MACs per call. Raw saved measurements
remain available for additional analysis. The synthetic fixture deliberately uses
one warm-up and two measurements per variant; only the smoke test overrides the
10/100 counts. For FP16 its measured latencies are 0.5 and 1.5 seconds for 128 tokens
each: mean iteration throughput is 170.6667 tokens/s, pooled throughput is 128
tokens/s, and measured peak memory is 3000 bytes. These are mock values.

The inference experiment synchronizes GPU work around timing and resets
the selected memory peak counter per call; this calculator cannot establish that
from saved numbers. `protocol_id` must identify hardware/software, input identity,
timing scope, memory-counter choice, storage-file scope, and profiler/counting
convention so incompatible runs are not combined. This is forward input-token
throughput; it must not be presented as autoregressive generated-token throughput.

Source callout: the paper uses PyTorch memory tools and Calflops, but does not
identify the precise memory counter, timing synchronization, or what its
Calflops 'model size' represents. We save artifact bytes and parameter count
separately and do not infer one from the other. MACs must come from the actual
profiler; changing quantization bits does not make this calculator invent a
smaller operation count. The CSV schema and explicit measurement conventions are
our interface, not a recovered author implementation. SLMQ_infer now reads these
saved summaries as described below; actual GPU measurement remains future work.


### Quantization-cost benchmarking from saved observations

Run `bash scripts/smoke_quantization_cost.sh` for CPU-only fixture tests. To inspect
the synthetic example through the production CLI:

```bash
mkdir -p work/data/results
cp tests/fixtures/quantization_cost.csv work/data/results/quantization_cost.csv
bash scripts/run.sh --config configs/acquisition.yaml --modules quantization_cost
# Output: work/data/benchmarks/quantization_cost.csv
```

`benchmarks.quantization_cost` in the SAME YAML declares input/output files,
every input-column mapping, and all summary settings:

```yaml
params:
  expected_repetitions: 1
  require_complete_run: true
  time_aggregation: mean
```

[The paper's track 3](https://arxiv.org/html/2511.13023v1#S4.SS2) measures the
whole quantization invocation, including calibration and optimization, and its
peak GPU memory. The producer must save one row per **completed** invocation:
shared model/variant/dataset/split/protocol fields, unique `call_id`, zero-based
`repetition`, finite positive `elapsed_seconds`, and nonnegative integer
`peak_gpu_memory_bytes`. The YAML maps these roles to the actual CSV headers;
values must already be seconds and bytes. Dataset/split identify calibration
data for this benchmark. There is no fabricated FP16 quantization cost.

The example uses one invocation per method. This repetition count is OUR explicit
choice because the paper does not state a repetition protocol. For repeated
invocations, `time_aggregation` selects `mean` or `median`; the result always saves
both, total/min/max elapsed time, and the maximum observed GPU peak. Neither
timing nor memory is estimated from inference results. The fixture reports
120/720/840 seconds and 800000000/2800000000/1600000000 bytes for three synthetic
methods; these are test data, not measured research results.

With `require_complete_run: false`, a prefix of completed repetitions can be
summarized, with actual/expected counts and `complete_run: false`. This does not
make a partially executed quantization invocation valid input. Gaps, repeated
indices, extra repetitions, duplicate call IDs, and invalid measurements raise.
Model/variant/dataset/split/protocol groups stay separate, even when multiple
files are read. Use a different protocol ID for different hardware, software,
calibration/optimization settings, timing boundaries, or memory counters.

When experiments are implemented later, implement environment observation and
capture it for every model run. Quantization observations must likewise cover
the full operation; the future producer must define GPU synchronization and reset the selected peak
counter before measurement. Raw observer samples should remain available,
linked to their call identity, beyond the summary fields this calculator reads.
The paper does not identify the exact memory counter or every timing boundary;
our eventual producer conventions must be explicit. This benchmark only consumes
saved data, using pipeline-runner file I/O. The SLMQ_quant composite is implemented
below; actual model execution remains future work.


### SLMQ_perf from saved accuracy and perplexity summaries

Run `bash scripts/smoke_slmq_perf.sh` locally. The production CLI stage reads the
previous calculators' saved CSVs; it never passes results between calculators in
memory, loads a model, or collects observations. In the same YAML,
`benchmarks.slmq_perf` maps accuracy CSV columns and optionally declares a
`perplexity` source with its own column mappings. Input paths, like other
benchmark inputs, resolve relative to `benchmarks.input_path`. The supplied
`../benchmarks/accuracy.csv` and `../benchmarks/perplexity.csv` point at the
previous calculators' outputs under the configured top-level folder. Change
these paths to your actual saved outputs; no missing stage is run automatically.

```bash
# Only compute the composite from existing saved summaries:
bash scripts/run.sh --config configs/acquisition.yaml --modules slmq_perf
# Or explicitly select its producers too; the handoff still happens through CSV:
bash scripts/run.sh --config configs/acquisition.yaml --modules accuracy perplexity slmq_perf
```

All choices live in YAML: baseline variant, dataset-to-split mapping, complete
suite requirement, dataset aggregation, score scale, and optional PPL input.
The example lists five accuracy tasks plus WikiText2 PPL. Set `perplexity: null`
for an accuracy-only composite, or intentionally reduce `params.datasets` for a
task subset. No additional task is inferred from whatever happens to be present.
Unexpected accuracy datasets/splits raise rather than being silently included.

For each model/variant/protocol/scoring-rule/accuracy-aggregation group, pair each
accuracy with the same model's baseline and form `variant_accuracy /
baseline_accuracy`. Accuracy input values must be fractions from the `accuracy`
column, not percentages or previously computed retention. If configured, PPL
contributes `baseline_perplexity / variant_perplexity` under the example's explicit
`perplexity.ratio_direction: baseline_over_variant`, because lower is better.
`variant_over_baseline` is available to test the direct-ratio interpretation.
Each selected task contributes one equal-weight ratio, regardless of its question
count. `root_mean_square` computes `sqrt(mean(ratio**2))`; `arithmetic_mean`
computes `mean(ratio)`. Both unscaled statistics are saved, along with the chosen
score and its value multiplied by `score_scale` (100 in the example).

**Paper interpretation callout:** [Equation 1 and Table 1](https://arxiv.org/html/2511.13023v1#S3.SS1)
use ambiguous expectation/summation wording and describe the inputs as accuracy,
while also displaying WikiText2 PPL. From the displayed SmolLM SmoothQuant W8A8
values, RMS over the five accuracy ratios gives 99.48; including inverse PPL as a
sixth term gives 99.32, matching that row. The same interpretation matches several
other displayed rows to rounding, but does not reproduce every reported value
exactly. This is an inference from the table, not verified author code. The
example therefore explicitly enables PPL and RMS, and a regression test checks
that arithmetic against the displayed row. It does not claim model reproduction.

Accuracy pairs must match question counts and protocol/scoring settings; a zero
baseline accuracy raises instead of being clipped. Summary files cannot prove
that the exact question IDs match, so their producers must enforce the cohort
contract. Optional PPL pairs must match window/token counts, log base, aggregation,
and protocol. Use the same suite-level `protocol_id` across its accuracy and PPL
outputs; it must describe the actual per-task evaluation settings. Different
models and scoring settings remain separate. More than one PPL summary for the
same model/variant/protocol raises; use a distinct protocol for a different PPL
setup. No score is capped at 100 when a variant improves on its baseline.

`require_complete_suite: false` permits missing accuracy tasks and reports actual
and expected dataset counts with `complete_suite: false`; required baseline pairs
must still exist. A configured PPL source still requires a matching PPL pair.
With PPL enabled, the dataset count includes its one additional task. Results also
save the baseline name, formula choice, whether PPL was included, and its log-base
and aggregation settings. The small CSV fixtures are synthetic and separate from
the displayed-paper-row arithmetic test. Environment observation remains future
experiment implementation work; nothing in this calculator implements it.


### SLMQ_infer from saved inference summaries

This is a **data-only calculator**. It reads numbers saved by the inference
benchmark and performs divisions and aggregation. It does not query GPU memory,
inspect model files, profile MACs, collect observations, time inference, or load a
model. Actual observation will be implemented with experiments later. All file
reads and writes remain in the pipeline runner.

Run `bash scripts/smoke_slmq_infer.sh` on the local Mac. The smoke test uses mock
CSV data and the same production calculator/CLI used for actual results:

```bash
# Calculate only from an existing inference summary CSV:
bash scripts/run.sh --config configs/acquisition.yaml --modules slmq_infer
# Explicitly run both DATA calculators when saved per-call measurements exist:
bash scripts/run.sh --config configs/acquisition.yaml --modules inference slmq_infer
```

The supplied `benchmarks.slmq_infer.input_files` reopens
`../benchmarks/inference.csv` relative to `benchmarks.input_path`. There is no
in-memory result handoff or automatic execution of a missing producer. Every
input column is mapped under `columns`; these are `InferenceResult` CSV fields.
`model_size` maps to `model_storage_bytes` in the example. Mapping it instead to
`model_parameters` requires changing `params.model_size_measure` to
`parameter_count` so the result records the actual interpretation.

Each nonbaseline row is paired with the same model/dataset/split/protocol's
baseline. The arithmetic reads ONLY these saved measurements:

| Ratio | Calculation |
| --- | --- |
| Memory | Baseline peak GPU memory / variant peak GPU memory. |
| Size | Baseline model size / variant model size. |
| TPS | Variant tokens/s / baseline tokens/s. |
| Inverse MACs | Baseline MACs per call / variant MACs per call. |

All numeric inputs must be positive and finite. Missing baselines, duplicate
summaries, or different paired shapes, warm-up counts, measured counts, token
counts, or throughput-aggregation settings raise. Shared protocol IDs must also
identify compatible hardware/software, timing scope, memory counters, profiler
conventions, and storage scope; summary numbers alone cannot verify that metadata.

Everything affecting selection or the chosen formula lives in YAML:

- `models` and `datasets` (dataset -> expected split) specify the cohort.
  The example selects one model on WikiText2; add the second paper model or larger
  checkpoint name when supplying those saved summaries.
- `baseline_variant` selects FP16 by name; `score_scale` is 100 in the example.
- `aggregation_scope: per_model` follows the table's per-model presentation;
  `all_models` pools selected model/dataset pairs and leaves output `model` blank.
- `cohort_aggregation: mean_ratios_then_rms` averages each of the three selected
  component ratios over pairs, then takes their RMS, following Equation 2's
  displayed ordering. `rms_all_ratios` instead takes RMS over all individual
  ratios. These differ when cohort ratios vary.
- `efficiency_measure` selects `tokens_per_second` or `inverse_macs`; both
  component means are always saved, regardless of which enters the score.
- `require_complete_cohort` requires every selected model/dataset per variant and
  protocol. With false, available pairs may be summarized with actual/expected
  counts and `complete_cohort` metadata.
- `require_complete_inputs` rejects source summaries marked as partial. With
  false, partial sources may be used, still requiring matching paired counts;
  `all_inputs_complete` records whether every paired source was complete.

**Paper interpretation callout:** [Equation 2 and Table 3](https://arxiv.org/html/2511.13023v1#S3.SS2)
specify TPS in the equation but publish MACs instead of TPS in the table. Using
inverse MACs in the efficiency term reproduces several displayed scores to their
reported precision: for example, the SmolLM SmoothQuant W8A8 row gives 285.3.
This numerical agreement is an inference, not proof of the authors' code. The
example YAML explicitly selects `inverse_macs` for that table interpretation;
it is an operation-count proxy and must not be called measured throughput.
Choose `tokens_per_second` for the metric defined in the equation. Tests check
both and use placeholder TPS only in the displayed-table arithmetic checks.
The paper's prose also discusses averaging models/datasets while its table shows
per-model scores; scope and averaging order are therefore explicit choices.

The score is RMS over memory, size, and the selected efficiency component,
multiplied by `score_scale`; the number of components is part of this named
formula. Scores can exceed 100 and are never clipped. Outputs save the chosen
formula/scope/size interpretation, paired counts and completeness, all component
means, and raw/scaled scores. Source CSVs remain available for further analysis.
The synthetic fixture has memory/size/inverse-MAC ratios of 2 and a TPS ratio of
3: the proxy score is 200, while the measured-TPS reading gives about 238.05.
These are mock inputs, not measured model results. SLMQ_quant is implemented
below; actual execution and observation are described in the experiment sections.


### SLMQ_quant from saved quantization-cost summaries

Run `bash scripts/smoke_slmq_quant.sh` locally. This calculator only divides and
aggregates saved CSV values. It does not quantize models, start an observer,
query a GPU, read checkpoints, or perform calibration. File I/O belongs to the
pipeline runner, and observations will be implemented with experiments later.

```bash
# Read the existing quantization-cost summary:
bash scripts/run.sh --config configs/acquisition.yaml --modules slmq_quant
# Or explicitly run BOTH data calculators with saved invocation costs available:
bash scripts/run.sh --config configs/acquisition.yaml --modules quantization_cost slmq_quant
```

In the same YAML, `benchmarks.slmq_quant.input_files` points at the cost
calculator's saved output (`../benchmarks/quantization_cost.csv`, relative to
`benchmarks.input_path`). Its `columns` maps every read field: run identity,
repetition count, completeness, time aggregation, quantization seconds, and peak
GPU memory bytes. There is no in-memory handoff or missing-stage backtracking.

[Equation 3](https://arxiv.org/html/2511.13023v1#S3.SS3) uses two ratios:
`maximum_quantization_time / method_time` and
`maximum_quantization_memory / method_memory`. The maxima are taken independently
and can come from different methods. No FP16 cost or baseline is fabricated.
Both time and memory must be positive and finite; zero denominators are rejected.
The main YAML explicitly supplies every comparison/formula choice:

- `models`, `datasets` (dataset -> calibration split), and `variants` define the
  comparison set. The example selects three W8A8 methods for one model on
  WikiText2 train. The paper identifies WikiText2 calibration but not that split;
  train is our explicit selection. Add the other paper model or the larger model
  only when supplying their saved results.
- `normalization_scope: per_model_dataset` finds maxima over selected methods
  separately for each model/dataset/protocol. `global` instead finds maxima over
  all selected models/datasets/methods, still separately for each protocol.
- `aggregation_scope: per_model` reports each model separately. `all_models`
  pools selected model/dataset cases and leaves output `model` blank.
- `cohort_aggregation: mean_ratios_then_rms` averages each ratio over cases and
  takes RMS over time and memory. `rms_all_ratios` instead takes RMS over every
  case's individual ratios. `score_scale` is 100 in the example.
- `require_complete_cohort` requires every selected model/dataset/variant for
  each protocol. With false, only supplied summaries determine the reference
  maxima; outputs are marked incomplete if the selected comparison set is missing.
- `require_complete_inputs` rejects cost summaries marked as partial. With
  false, partial summaries may contribute, and `all_inputs_complete` records
  whether all selected inputs for that protocol were complete.

Changing the selected methods or accepting partial data can change ALL normalized
scores. Keep the comparison set fixed across reported comparisons; do not compare
a partial cohort's score as if it used the full references. Output records include
cohort completeness, actual/expected model-dataset case counts, expected method
count, minimum/maximum observed reference-method counts, reference time/memory
ranges, mean component ratios, formula choices, and raw/scaled scores. The
reference ranges have one value for the common single-model/single-dataset case.

Duplicate summaries, unconfigured model/dataset/variant names, wrong calibration
splits, and inconsistent repetition counts or time aggregation within a reference
pool or output cohort raise. Different protocol IDs never share reference maxima.
Use a shared suite-level protocol for compatible methods, identifying hardware,
software, calibration/optimization settings, timing boundaries, and memory-counter
conventions. Those are provenance requirements, not measurements made here.

**Paper interpretation callout:** the Equation 3 explanation describes per-model/
dataset maxima, then also refers to global extrema and averaging over models.
The example explicitly chooses per-model/dataset normalization and per-model
reporting, consistent with the interpretation of Table 4; global normalization
and pooled reporting remain configurable. Several displayed rows agree with this
arithmetic to the reported precision, but not all values can be recovered exactly
from the published inputs. For example, the displayed SmolLM SmoothQuant values
give about 549.49 under this calculation, whereas the table reports 549.4. The
tests preserve this difference rather than adjusting the formula to force a match.
This is an explicit interpretation, not verified author code or model reproduction.

The synthetic fixture uses times 10/20/40 seconds and peaks 400/200/100 bytes.
References are 40 seconds and 400 bytes, yielding time/memory ratios (4,1), (2,2),
and (1,4). These mock values test the calculation without hardware measurements.
All seven benchmark calculators now have local smoke scripts. Their completion
means saved data can be analyzed. Accuracy, perplexity, inference, and boundary
observation are now implemented separately. SmoothQuant W8A8/W4A8 accuracy evaluation is implemented;
OmniQuant/SpinQuant CPU production integration is now complete for the tested
SmolLM and Qwen paths. Separate CUDA backends and a Docker node suite are now
prepared below; NVIDIA/container validation remains future work.

## Shared quantization environment

SmoothQuant, OmniQuant, and SpinQuant must use one shared, pinned Docker runtime:
the same exact Python version, CUDA toolkit/runtime, PyTorch build, Transformers,
Accelerate, Datasets, and shared dependency versions. Do not introduce separate
method-specific environments or install packages during pipeline execution.
Full-model baselines used in comparisons must use this same runtime as well.

The starting compatibility target comes from the notebook's Python 3.11
environment: PyTorch 2.9.1 with CUDA 13.0 (`cu130`), Transformers 4.44.2,
Accelerate 0.34.2, and Datasets 2.20.0. Pin the exact Python patch version,
container base, remaining dependencies, upstream repository commits, and CUDA
extension sources when building the shared image. Include the notebook's
OmniQuant dtype fixes and SpinQuant checkpoint-loader fix as explicit, versioned
compatibility patches. Build CUDA extensions against the shared stack.

This is our chosen common environment, not a claim that the notebook recorded
every dependency or already tested all methods together. SmoothQuant's original
Colab-kernel versions were not fully recorded. Validate each method against the
common stack; document any incompatibility before changing that stack for all
methods. The host still needs a compatible NVIDIA driver. Shared-image builds
and real CUDA execution remain untested until checked on the target node.

Implement and test one quantization method per commit, including its saved-model
restoration and minimal pipeline check. Record the final common versions,
compatibility patches, and validation limits here as implementation proceeds.

### SmoothQuant: first method

The `quantization` Docker target starts the common runtime: Python **3.11.14**,
CUDA toolkit **13.0.2**, Torch **2.9.1/cu130**, Transformers **4.44.2**, Accelerate
**0.34.2**, and Datasets **2.20.0**. The CUDA base is pinned by digest and the Python
source by SHA-256. Additional direct dependencies are pinned in
`environment/requirements-quantization.txt`; the build records all resolved
packages in `/opt/quantization-environment.txt`. Transitive Python dependencies
and apt packages are not yet a complete rebuild lock; reuse the same built image
for comparisons. Do not treat a separately resolved build as identical without
checking its recorded environment. The local Mac checks use Python 3.11.18 and
CPU Torch, so they do not validate this Linux/CUDA image.

SmoothQuant source is pinned to
[`c61476d`](https://github.com/mit-han-lab/smoothquant/tree/c61476d728e42ae0d8a35e7e78494edcac3237b5).
Our versioned `environment/patches/smoothquant_compat.patch` adds Qwen2 decoder,
RMSNorm, attention and MLP classes to the existing Llama-like dispatch. It also
passes the selected 4/8-bit weight width into the existing symmetric absmax
quantization functions; eight-bit activation rounding stays unchanged. This
extension is needed because the pinned upstream dispatcher hardcodes W8A8. This is our compatibility
extension, not upstream Qwen support or a reported paper implementation. Runtime
checks require the pinned, patched build and reject unsupported architectures or
conversion that leaves decoder linear layers unconverted.

The notebook uses upstream `smoothquant.fake_quant`: rounded/dequantized floating
weights and runtime activation rounding. **This evaluates W8A8/W4A8 quantization
error in floating point, not packed
INT8 storage or accelerated INT8 kernels.** Saved byte counts and measured
latency/memory describe this simulation, serialization format and selected float
dtype; they do not establish INT8 compression or acceleration. The original full
parameter count is retained because converted weights become buffers.

Keep the one YAML as the source of runtime settings:

- `model_loading.quantized_path: null` selects the full baseline.
- Set it to a model-specific folder, for example
  `models/quantized/smollm135m/smoothquant_w8a8`, to select SmoothQuant. An existing
  folder warns and is restored; a missing folder triggers linear full-model
  acquisition, quantization, saving and restoration. An explicit missing full
  `checkpoint_path` raises instead of guessing a different checkpoint.
- `quantization.settings` holds widths, quantization granularities, BMM-input
  quantization, alpha, tokenizer special-token behavior and max calibration length.
  Calibration source/split/column, count, shuffle seed, minimum characters, observer
  and cost-output paths live once in `experiments.quantization_cost`.
- Paper section 4.1 specifies W8A8 and W4A8 with symmetric weights and
  activations. Select `weight_bits: 8` or `4`; the activation width is eight and
  both symmetry flags must be true. Use distinct variants/artifact/output paths
  for each setting. Unsupported widths or symmetry choices raise.
- The paper names WikiText2 but omits calibration count, length, seed and alpha.
  We use the pinned upstream [calibration defaults](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py):
  512 rows, length 512, shuffle seed 42, and alpha 0.5 from `ppl_eval.py`.
  Selecting WikiText2 train and excluding blank rows are explicit data choices;
  no additional minimum-length filter is imposed. These are disclosed fallbacks,
  not recovered author settings. The old 16-row/length-128 defaults were notebook
  smoke settings, not the research recipe.
- When switching from baseline to simulation, set each selected experiment's
  `variant` and fresh output paths explicitly. Change model-specific artifact and
  result paths when changing `run.model`. Keep the comparison protocol fixed.

`src/quantizers/smoothquant.py` performs calibration/conversion in memory.
`src/pipelines/quantization.py` owns saved state, architecture/tokenizer files and
an `artifact.yaml` recording the recipe, model/source revisions, library versions
and replaced layers. It publishes the complete artifact directory by rename.
Restoration constructs the correct wrappers and strictly loads saved state; it
needs neither calibration data nor the full checkpoint files. Config/model/recipe
mismatches raise. Folder existence alone never certifies a valid artifact.
A power-loss durability guarantee for directory publication is not claimed.

```bash
# Build once on the node, and use this same image for compared full/quantized runs:
docker build --target quantization --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" -t slmquant:shared .
# Within that runtime, after configuring paths and selecting quantized_path:
python -m src.pipeline_runner --config configs/acquisition.yaml --modules model datasets quantize
python -m src.pipeline_runner --config configs/acquisition.yaml --modules experiment_accuracy
# Fast SDK-free regressions in the development environment:
bash scripts/smoke_smoothquant.sh
# Actual tiny seeded Llama/Qwen2 pipeline checks in the installed shared runtime:
python -m scripts.check_smoothquant_real --tiny
# Actual selected checkpoint on the node; uses saved source model/datasets:
python -m scripts.check_smoothquant_real --config /path/to/config.yaml
```

The configured check uses temporary artifact/results, one pending question/window/
measurement per invocation, and the same production CLI and benchmark modules.
It uses two calibration records of at most 32 tokens by default;
`--calibration-samples` and `--calibration-length` change those diagnostic limits
without changing the production YAML defaults.
It cleans temporary outputs while retaining source checkpoints/datasets. The tiny
check additionally compares saved/restored tensors and logits with an in-memory
reference, then hides the full checkpoint before fresh-process experiment runs.
Use the configured check with `device: cuda:0` to validate the target GPU. The
`--tiny` check is deliberately CPU-only and does not substitute for that check.
OmniQuant/SpinQuant CPU adapters were added in separate method commits. Their
dependencies share this image; GPU initialization/validation is a later task.

Validation for this method: all 122 SDK-free tests, Ruff lint/format, strict mypy
and shell syntax passed. Real seeded Llama/Qwen2 tests passed reference tensor/
logit comparisons, explicit and automatic creation, native reuse, and fresh
restoration with the baseline/calibration folders hidden. Pinned pretrained
SmolLM-135M and Qwen2.5-0.5B passed CPU FP16 creation, restoration, accuracy,
perplexity, inference, per-module continuation and saved-data benchmark handoff.
Temporary quantized checkpoints/results were removed; source downloads were
retained. These are smoke checks, not paper results. The shared Docker build,
CUDA execution/telemetry, MPS quantization, larger models and full research runs
remain untested. OmniQuant/SpinQuant CPU adapters are covered in the sections below.

### Notebook audit before the next method

Do not infer integer deployment from successful notebook generation. Its OmniQuant
runner reloads an HF model and applies SmoothQuant fake-W8A8 wrappers, which does
not faithfully restore OmniQuant's own quantization operators. Its ordinary
SpinQuant PTQ path also uses simulated quantization. These paths need independent
method validation; neither is an automatic replacement for real W8A8 execution.

The inspected [OmniQuant packed path](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py)
requires 2/3/4-bit weights and at least 16-bit activations. The documented
[SpinQuant deployment path](https://github.com/facebookresearch/SpinQuant/tree/8f47aa3f00e8662caf1a484153920a07e5281c3a#3-export-to-executorch)
uses ExecuTorch W4A8. Changing to either deployment path changes the execution
protocol and requires model/backend/bit-setting support checks in the common
environment. Correct simulation-based accuracy evaluation and real low-bit
deployment are distinct implementation scopes. Our selected direction is the
paper's method/bit/symmetry protocol, with pinned upstream implementations and
explicitly documented gaps where the paper does not identify its execution
backend or hyperparameters. We do not silently substitute another quantizer.

### Paper method settings and remaining reproduction gaps

[Section 4.1](https://arxiv.org/html/2511.13023v1#S4.SS1) specifies both W8A8 and
W4A8 for all three methods: SmoothQuant uses symmetric weights/activations;
OmniQuant uses asymmetric weights and symmetric activations; SpinQuant uses
asymmetric weights/activations. Those choices take precedence over the notebook
smoke recipe and any conflicting upstream defaults. Other settings stay in YAML
and their upstream source/default or our explicit adaptation must be documented.

The paper does not identify the integer kernels/export format or publish pinned
adaptations for these model families. We can implement and test its stated
quantization rules and measure our concrete implementation, but cannot certify
an identical unpublished deployment backend. Floating simulation must retain
that label in accuracy and performance observations. We will not present its
storage/throughput as integer-kernel savings or tune counters to match Table 3.

The SmoothQuant correction passed real numerical grid checks at four/eight bits,
seeded Llama/Qwen2 pipeline checks at both widths, and pretrained SmolLM/Qwen
W4A8 CPU FP16 quantize/save/restore/accuracy/perplexity/inference/continuation/
benchmark checks with small calibration inputs. Full 512-sample calibration,
CUDA and Docker execution remain untested. OmniQuant and SpinQuant now have
separately tested CPU production adapters as documented below.

### Standalone quantization trials

Each driver reads the selected single-method config, acquires only the selected model
and calibration dataset, quantizes, saves, and generates the configured prompt.
`reproduction` supplies the small trial limits and output location. It does not
change the production research limits. One method runs per Python process.

```bash
python -m scripts.reproduce_smoothquant --config configs/acquisition.yaml
python -m scripts.reproduce_smoothquant --config configs/acquisition.yaml --restore

python -m scripts.reproduce_omniquant --config configs/omniquant_cpu_smoke.yaml --prepare-source
python -m scripts.reproduce_omniquant --config configs/omniquant_cpu_smoke.yaml
python -m scripts.reproduce_omniquant --config configs/omniquant_cpu_smoke.yaml --restore

python -m scripts.reproduce_spinquant --config configs/spinquant_cpu_smoke.yaml --prepare-source
python -m scripts.reproduce_spinquant --config configs/spinquant_cpu_smoke.yaml
python -m scripts.reproduce_spinquant --config configs/spinquant_cpu_smoke.yaml --restore
```

All three drivers call production modules directly. `--prepare-source` on a CPU
backend prepares pinned source and applies the versioned CPU patch; it installs
no packages and loads no model. The production CLI also supports that explicit
setup stage through `run.modules: [prepare_quantizer, ...]`. Existing native
artifacts log a warning and restore; `--restore` requires one. Use fresh output
paths when changing a saved recipe.

CPU OmniQuant/SpinQuant use `model_loading.quantized_path`, the configured cost
artifact folders and production experiment CSV contracts. Source/state/calibration
identities are checked on restore. The old duplicated prototype implementations,
source helpers and unused prototype-only YAML were retired after integration.

The local CPU checks use Python 3.11.18, Torch 2.9.1, Transformers 4.44.2,
Accelerate 0.34.2 and Datasets 2.20.0. The shared NVIDIA image remains Python
3.11.14 / Torch 2.9.1 cu130 with the same method/library pins. No Docker build,
CUDA execution or driver-compatibility claim follows from a Mac CPU pass.

These are floating quantization-error accuracy backends. They do not demonstrate
packed integer execution or low-bit deployment speed/storage savings. CPU source
adaptations and training-loop settings are explicit. CPU Qwen adaptation is
documented below; full research and larger-model validation remain pending.

### One-config SmoothQuant pipeline smoke

`python -m src.pipeline_runner --config configs/smoothquant_smoke.yaml` runs fresh
acquisition, two independent quantizations, three ARC-Easy questions, three
perplexity windows, three measured forwards and the four saved-data benchmarks.
It keeps inputs, both checkpoints, observations and summaries under the configured
root. Explicit quantization-cost execution runs before loading the selected
artifact; its repetitions always load separate full-model copies. The smoke uses
CPU FP16 and short inputs; these are not paper accuracy/performance results.

**Pending NVIDIA-node check:** use the shared `quantization` image, change the smoke
config's device to `cuda:0`, select a fresh root and enable both benchmark GPU-memory
requirements. First run `python -m scripts.check_nvidia_real --config <config>` to
check `nvidia-smi`, a real CUDA matrix multiply and the allocator peak. Then run the
same full pipeline command and inspect the CUDA/NVML environment and sample fields.
The NVIDIA preflight, shared image build and real GPU pipeline still need node
validation; the Mac CPU result does not validate those paths.

### Production SpinQuant CPU implementation

The factory now selects `implementation: cpu` for `method: spinquant`. Prepare the
pinned source once with `python -m scripts.prepare_quantizer_source --config
configs/spinquant_cpu_smoke.yaml`, then run the standard production CLI with that
same config. It downloads inputs, learns rotations, saves native checkpoints,
restores them for accuracy/perplexity/inference, and calculates saved-data benchmarks.
`scripts/reproduce_spinquant.py` now calls these production objects directly.

This separate CPU implementation preserves upstream Hadamard, SGDG, rotation and
asymmetric W4/W8-A8 RTN operations, replacing the CUDA Hadamard kernel with its
Torch butterfly reference. The CPU learning loop uses the configured constant
learning rate with no scheduler, gradient clipping or AMP; this is an explicit
adaptation, not a claim to reproduce unspecified paper training hyperparameters.
KV remains at the configured FP16 precision. Native state includes learned rotations
and losses. Algorithms return typed results; only pipeline/setup classes access files.

Real pinned SmolLM-135M CPU FP16 passed the full fresh-download production flow:
two independent quantizations, three ARC-Easy questions, three perplexity windows,
three measured forwards and all four base benchmark summaries. All 31 rotations
changed during both optimization runs. CUDA and MPS implementations, Docker
execution, full calibration and GPU memory scores remain pending. Qwen CPU adaptation
and validation are documented below.
All three methods have now passed individual and combined CPU production runs.
The branch remains open for review; NVIDIA and full research validation are pending.

### Production OmniQuant CPU implementation

`method: omniquant` with `implementation: cpu` now uses the same native-artifact
pipeline and experiment runners as the other CPU backend. Use
`configs/omniquant_cpu_smoke.yaml`: prepare its pinned source once, then invoke
`python -m src.pipeline_runner --config configs/omniquant_cpu_smoke.yaml`.
The reproduction script now calls production objects; the duplicated standalone
prototype was removed. Source/API/GQA adaptations remain pinned and disclosed.

Learned clipping and equivalent transformations consume the calibration texts
provided by the pipeline and return model/tensor state. Upstream checkpoint writes
are disabled in this CPU patch; native state is written only at the pipeline boundary.
Parameter counts are captured before conversion because fake-quantized weights
become buffers; saved physical bytes still include the full native artifact.

The final explicit-CPU OmniQuant source patch also replaces CUDA AMP/scaler calls
with disabled CPU scaling/null contexts and removes optional packed-CUDA imports.
A fresh pinned SmolLM-135M run passed two quantizations, three questions, three
perplexity windows, three measured forwards and all four benchmark outputs; both
repetitions updated 420 clipping-parameter tensors. Native offline prompt restoration,
131 tests, Ruff and strict mypy passed. Combined-method execution also passed the six-case run below.

### One-config combined CPU production smoke

```bash
python -m src.pipeline_runner --config configs/all_quantizers_cpu_smoke.yaml
```

This preset prepares pinned sources and downloads shared inputs once, then runs
SmoothQuant, SpinQuant CPU and OmniQuant CPU at both W8A8 and W4A8. The selected
model is pinned SmolLM-135M. Every case uses three ARC-Easy questions, three
32-token perplexity windows, one profile/one warmup/three measured forwards and
two independent quantizations. These limits are explicit smoke choices.

`run.matrix.output_path` contains one folder per configured variant: resolved
config, logs, checkpoints, per-call CSV/environment files and benchmark summaries.
`run_status.csv` records each completed production process. Inputs are shared on
disk; no live model/result is handed between cases. `run.matrix` is optional;
ordinary single-method/module invocations retain their existing behavior.

Validation: all six cases passed from fresh model/dataset downloads through 132
observed calls, 12 native checkpoints and 24 benchmark CSV files. Independent
saved-data calculations matched; the pinned model SHA-256 matched Hub metadata.
The same three question IDs were used in every case. GPU-dependent composites
remain unavailable on CPU; this run calculates the four base summaries only.

### Qwen2.5-0.5B OmniQuant CPU validation

`configs/qwen_omniquant_cpu_smoke.yaml` selects the pinned Qwen checkpoint, a real
FP16 reference and OmniQuant W8A8/W4A8 production cases. The CPU patch preserves
Qwen's biased Q/K/V projections and seven-way GQA while adapting its Transformers
4.44.2 cached-RoPE API to the wrapper's batched position embeddings. This is a
specified model-family adaptation, not recovered author code.

Run `python -m scripts.check_qwen_cpu_math --config <config> --method omniquant`
after source preparation to check the unquantized wrapper against a Qwen numerical
fixture with nonzero biases. The separate pretrained production test passed fresh
Qwen/model/dataset acquisition, native restoration, three questions/windows/forwards,
two quantizations per width and the four base benchmark summaries. The FP16
reference uses the same question IDs and token windows for retention calculations.


### Qwen2.5-0.5B SpinQuant CPU adaptation

`configs/qwen_spinquant_cpu_smoke.yaml` runs both widths through the production
pipeline. A structural Qwen2-to-Llama decoder adapter preserves the original
Q/K/V biases, GQA, RoPE, dimensions and complete pretrained state; the saved
architecture records `cpu_source_model_type: qwen2`. The patch rotates V biases
with their weights and supplies an exact Paley order-76 Hadamard matrix for
Qwen's 4864-wide MLP. These are our explicit adaptations, not upstream support.

`python -m scripts.check_qwen_cpu_math --config <config> --method spinquant`
checks nonzero-biased Qwen logits before conversion, exact Hadamard orthogonality,
and online versus folded rotations. The pretrained Qwen W8A8/W4A8 smoke uses
three questions/windows/measured forwards and two independent quantizations per
width. CPU integration results do not validate CUDA kernels or paper-scale quality.


### Saved-result retention and performance scoring

Run `python -m src.pipeline_runner --config configs/retention_benchmark.yaml`
after the Qwen OmniQuant preset. Change its root and input-file lists to compare
other saved runs. This CLI performs only CSV reads and calculations and was
validated without Torch installed. Column mappings, baseline, task suite, scoring
rules, ratio direction and aggregation remain in YAML.

The paired CPU validation now covers SmolLM-135M and Qwen2.5-0.5B FP16 references
and all three quantizers at both widths: 14 cases, 304 observed calls and 24 native
quantized artifacts. Saved calculations produced 28 accuracy summaries, 14 PPL
summaries and 24 SLMQ_perf rows. Independent arithmetic checks passed.
These are three-record integration checks, using ARC-Easy plus WikiText2, not the
paper's complete task suite or evidence for the accuracy-retention hypothesis.

`zero_baseline: error` remains the default. For tiny diagnostic samples,
`record_null` writes blank retention/composite values with
`undefined_zero_baseline` status and the affected dataset names. It does not
remove the undefined component. Six SmolLM sum-scoring composites are undefined
because that FP16 sample scored zero; the other 18 composites are finite.
The GPU-dependent SLMQ_infer and SLMQ_quant calculators have fixture coverage but
await actual NVIDIA memory observations. No CPU memory is substituted for GPU
memory. Docker, CUDA execution, full calibration and larger-model runs remain
untested and belong to the next milestone.


### Explicit CPU memory proxy composites

`python -m src.pipeline_runner --config configs/cpu_proxy_benchmark.yaml` reads
existing per-call CSVs and runs the same inference/cost summaries and composite
calculators. Set `process_rss_column` to the observer's endpoint RSS header. The
summary retains `max_end_process_rss_bytes` separately; GPU peaks are unchanged.
The maximum uses only measured inference calls, or all quantization repetitions.
Missing, duplicate or unmatched RSS calls raise instead of silently shrinking the
cohort. No experiment/model-call schema or observer behavior changes.

For CPU proxies, configure `memory_measure: max_end_process_rss_proxy` and map
`memory_bytes` to `max_end_process_rss_bytes`. Outputs identify themselves as
`slmq_infer_cpu_proxy` / `slmq_quant_cpu_proxy`. The real GPU default remains
`cuda_allocator_peak`, mapping `memory_bytes` to `peak_gpu_memory_bytes`; legacy
SLMQ column keys are accepted when loading older saved configs.

The real two-model CPU observations produced 12 inference proxy scores and 12
quantization proxy scores. Independent RSS selection and score arithmetic checks
passed, without Torch installed. These test data flow only: endpoint RSS includes
allocator/process state, misses within-call peaks, and is not comparable to GPU
allocator memory or the paper's reported composites. This diagnostic config pools
both widths for cost normalization explicitly; select a separate fixed-width
method cohort for each scientific comparison.


### CUDA OmniQuant implementation (node validation pending)

`configs/omniquant_cuda_smoke.yaml` selects a separate
`OmniQuantCUDAQuantizer` through the same factory. It reuses the tested learned
clipping/equivalence algorithm; `omniquant_cuda.patch` restores CUDA autocast and
grad scaling, retains the Qwen/GQA fixes and disables upstream persistence.
`deactivate_amp` is explicit. Native conversion results and file handling now use
device-neutral names under `models/native_quantizer.py` and
`pipelines/native_quantization.py`; CPU artifact format/recipes remain readable.
CUDA artifacts record a distinct format and implementation, so they cannot be
silently mistaken for CPU artifacts.

The pipeline synchronizes before/after CUDA calibration and conversion, resets
and reads the actual allocator peak, then saves outside that timing interval.
Loading uses the configured device. A missing/mismatched device raises with no
fallback. The existing reproduction driver calls this backend when its YAML
selects CUDA. All methods use the shared `quantization` Docker target.

Local validation passed 145 tests, Ruff, strict mypy, pinned CUDA-patch application,
Qwen wrapper algebra on CPU and the real unavailable-CUDA guard. A new pretrained
Qwen CPU regression also passed conversion, native save/reload, one question,
one PPL window, inference profiling/warmup/three forwards and all four summaries.
These checks do not validate CUDA execution, AMP numerics, GPU peaks or Docker.


### CUDA SpinQuant implementation (node validation pending)

`configs/spinquant_cuda_smoke.yaml` selects `SpinQuantCUDAQuantizer` and the
original compiled CUDA Hadamard autograd operator. Its versioned patch keeps the
Qwen Paley-76/bias adaptations and passes learned rotations in memory, retaining
upstream CUDA rotation/RTN placement. Native persistence remains in the pipeline.
Cosine/constant scheduling, warmup steps, gradient clipping and optional BF16
autocast are explicit CUDA settings. The official rotation launch uses cosine and
BF16; our runner is a single-GPU loop, not its distributed Trainer/FSDP launcher.
The existing CPU constant-LR/no-autocast/no-clipping policy is unchanged.

Local validation passed 147 tests, Ruff, strict mypy and pinned CUDA-patch
application. A new pretrained Qwen CPU regression passed learning, native
save/reload, one question/window, inference and all four summaries through the
shared code. CUDA extension execution, BF16 training, GPU timing/memory and Docker
remain unvalidated until the prepared NVIDIA smoke runs.


### Prepared Docker/NVIDIA smoke suite

Run on the Linux NVIDIA node from this checkout:

```bash
bash scripts/smoke_cuda.sh /absolute/writable/output_folder
```

The default single config is `configs/all_quantizers_cuda_smoke.yaml`; optionally
pass another config as the second argument. Its `cuda_smoke.models` list selects
SmolLM-135M and Qwen2.5-0.5B. The wrapper builds the shared `quantization` target and
runs the real production CLI in Docker, with no package installation at runtime.
The image also contains both pinned/patched native-quantizer source trees.

The suite performs CUDA matmul plus compiled Hadamard forward/backward preflight,
then fresh model/dataset acquisition, FP16 and all six quantized cases per model,
three ARC questions, three PPL windows, inference profile/warmup/three forwards,
and two independent quantizations per quantized case. Each case gets a separate
process and a fresh-process checkpoint placement check. GPU allocator peaks are
required. Existing per-call writers and observer sidecars remain the file boundary.

Afterward, benchmark-only CLI invocations calculate paired accuracy retention,
SLMQ_perf, actual GPU SLMQ_infer and SLMQ_quant. Cost normalization compares the
three methods separately at each weight width. The small configured task subset
and any zero-reference undefined scores remain explicit; these are integration
checks, not paper-scale scientific results or packed-integer speed claims.

All intermediates are retained under `<output_folder>/run/`: shared `inputs/`,
per-model `runs/<variant>/` configs/logs/checkpoints/CSVs, `cuda_validation.json`
for each case, `comparison_configs/`, `comparisons/` and the final
`cuda_smoke_passed.json`. Build and suite logs are beside `run/`. A pre-existing
run root raises; use a fresh output folder. The main production CLI still allows
individual configured modules/cases independently.

A GPU-free configuration/path check is available locally:

```bash
python -m scripts.check_cuda_pipeline_real --config configs/all_quantizers_cuda_smoke.yaml --plan
```

It explicitly reports that no GPU execution occurred. Local checks cover derived
paths, separate width cohorts, baseline pairing, GPU/proxy guards and SDK-free
imports. Docker is unavailable on this Mac, so image builds and all CUDA/AMP/BF16
execution remain **untested**. Do not merge this CUDA branch as GPU-validated until
the node suite passes. Existing CPU numerical and pretrained regressions remain
covered separately.

Environment: every CUDA case and FP16 reference uses the SAME Python 3.11.14,
Torch 2.9.1 cu130, CUDA toolkit 13.0.2, Transformers 4.44.2, Accelerate 0.34.2 and
Datasets 2.20.0 image. The host needs a compatible NVIDIA driver (R580 or newer
under CUDA 13 minor-version compatibility; see the
[NVIDIA release notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/))
and Docker GPU access via the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
`setup.sh` installs Docker where supported; it does not install/replace the host
GPU driver or configure a managed cluster's GPU runtime. Model/dataset acquisition
needs Hub access or pre-provisioned inputs. The Mac's CPU diagnostic Python patch
release remains 3.11.18 and is not claimed to validate the container runtime.
