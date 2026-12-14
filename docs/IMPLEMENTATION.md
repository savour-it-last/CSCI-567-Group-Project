# Implementation details

## Module implementations

The original scaffold above remains a design reference. The production path uses
these implementations; it does not select dummy factories for real experiments.

| Module | Implementation and responsibility |
| --- | --- |
| Configuration and CLI | `src/models/config.py` defines typed configs; `src/pipeline_runner.py` reads PyYAML with `TopLevelConfig(**yaml_dict)` and selects stages. |
| Acquisition | `ModelDownloader` and `DatasetDownloader` are separate classes. The pipeline chooses destinations, downloads missing inputs and validates configured columns. Existing folders warn and skip. |
| Model loading | `HuggingFaceModelLoader` loads the chosen full checkpoint and tokenizer through HF Auto classes. Architecture comes from the checkpoint. Both model families share this loader. |
| Quantization dispatch | `MeasuredQuantizerFactory` checks that the requested method matches the configured recipe. `QuantizationPipelineFactory` selects the real backend. Unsupported or mismatched methods raise. |
| SmoothQuant | `src/quantizers/smoothquant.py` implements calibrated smoothing and W8A8/W4A8 conversion using the pinned patched source. `src/pipelines/quantization.py` owns its native artifact I/O. |
| OmniQuant CPU | `src/quantizers/omniquant_cpu.py` performs learned clipping and equivalent transformations with the pinned source and explicit GQA/Qwen adaptations. |
| SpinQuant CPU | `src/quantizers/spinquant_cpu.py` learns R1/R2 rotations with SGDG and applies final RTN. The CPU implementation uses the Torch Hadamard reference and its documented learning policy. |
| CUDA backends | `src/quantizers/omniquant_cuda.py` and `src/quantizers/spinquant_cuda.py` select separate CUDA objects/patches over the shared algorithms. OmniQuant exposes AMP policy; SpinQuant exposes scheduling, warmup, clipping and optional BF16 autocast and uses the compiled Hadamard operator. |
| Native artifact boundary | `src/pipelines/native_quantization.py` saves/restores OmniQuant/SpinQuant state, config and tokenizer. Algorithms return typed conversion results and do not write artifacts themselves. |
| Experiments | Classes under `src/experiments/` accept one entry and return one typed result. `EntryController` is the generator over entries and attaches observations. |
| Model calls | Classes under `src/model_runners/` perform likelihood, forward/profile or quantization calls. Their inputs/results are typed. |
| Observation | `EnvironmentObserver` collects start/end and optional periodic measurements. The pipeline writes the combined flat call row and environment sidecar. |
| Benchmarking | Classes under `src/benchmarks/` calculate from supplied saved records. The benchmark pipeline reads/writes CSVs; no model or GPU is required. |
| Serial variant runs | `src/pipelines/matrix.py` derives independent production CLI configs/processes for the selected variants, sharing only acquired files. |
| Reproduction scripts | One `scripts/reproduce_<method>.py` entry point calls the production method and can restore its artifact for a short prompt. It is not a duplicate quantizer. |

### Configuration, models and paths

`configs/acquisition.yaml` contains the commented reference schema. The smaller
`configs/*_smoke.yaml` presets provide complete, bounded configurations. Config
comments distinguish reported paper settings, our explicit choices and parameters
that change when switching models.

- `top_level_path` is resolved relative to the YAML file. Relative module paths
  resolve under that root; absolute paths stay absolute.
- `paths.full_models` and `paths.datasets` identify shared inputs. Datasets are
  not copied into intermediate experiment folders.
- `run.model` selects one configured checkpoint per independent run. The supplied
  names include `smollm135m`, `qwen05b` and the larger `smollm17b` extension.
- `model_loading.quantized_path: null` selects full weights. A configured existing
  quantized folder is restored; a missing one triggers the selected quantization
  path from full weights. An explicitly missing full checkpoint path raises.
- Dataset source/subset/revision and experiment input-column mappings are explicit.
  `run.datasets` selects acquisition/verification inputs; accuracy execution selects
  its task using `experiments.accuracy.execution.dataset`.
- Each experiment owns configured output filenames and variant/protocol labels.
  Benchmark `input_files` point at those saved files. A producer's output path is
  its consumer's input path; no live result object crosses stage boundaries.

No separate base-weight fine-tuning stage is implied. Quantizer calibration and
optimization are the training operations used by this project.

### Experiment contracts and persistence

| Stage | One completed result | Main saved values |
| --- | --- | --- |
| `experiment_accuracy` | One answer-choice likelihood call; all choices form a question | Question/choice/reference IDs, log-probability sum, choice characters, scored tokens and truncation/context information |
| `experiment_perplexity` | One token window | Token offsets, target count and negative-log-likelihood sum |
| `experiment_inference` | One profile, warmup or measured fixed-input forward | Phase/iteration, elapsed time, input shape, processed tokens, GPU peak, native storage bytes, original parameter count and MACs |
| `experiment_quantization_cost` | One complete calibration/optimization/conversion invocation | Artifact path, elapsed time, optional GPU peak, worker PID/device/Torch version and measurement scope |

Accuracy `record_limit: 1` means one pending question including its missing choices.
Perplexity limits pending windows; inference limits pending measured calls;
quantization cost limits pending repetitions. Omit a limit or set it to `null`
for all pending entries. `skip_completed_calls` uses saved call IDs/signatures;
settings that change the run require matching compatible records or a fresh output.
Each completed call is flushed and fsynced immediately by the pipeline writer.
A failed call has no completed result row and can be retried.

The cost experiment has real backends for all three methods. Each repetition
loads fresh full weights. The current backends measure in-process and return that
worker's PID/device/Torch version and scope. A matrix launcher does not supply its
child worker's memory counter. Backend timing covers tokenization, calibration,
method-specific optimization and conversion, excluding full-model loading,
artifact serialization and later restoration. The outer observation interval also
covers native saving, so its elapsed scope differs from the backend timer.
CUDA timing synchronizes before/after conversion and resets/reads the selected
allocator peak. These GPU code paths still require node validation. CPU GPU-peak
fields remain empty. An artifact without its completed cost row warns
and stops because past timing cannot be reconstructed; nothing is overwritten or
assigned a fabricated measurement.

### Observer and environment data

Configure `observer.metrics`, `sampling_interval_seconds`, unavailable-metric
policy, synchronization, peak reset and metadata capture in the same YAML.
Groups cover process CPU/time/RSS/VMS/threads, device allocator memory and optional
NVML utilization, memory-I/O, temperature, power and clock readings. Environment
sidecars include configured hardware/software/source/model information and the
resolved config; unavailable metrics either raise or record null with reasons.

A completed call's start/end and periodic snapshots are flattened into that call's
CSV row. Periodic prefixes are `second_N_*` for a one-second interval and
`sample_N_*` otherwise. Companion `_environment.csv` files hold environment rows
linked by environment IDs. The observer returns the call's readings together;
there is no independent write per timestamp or per generated token.
Current scientific summaries consume call-level measurements. Periodic columns
remain available for inspection/future calculations. Process RSS samples are not
within-call peaks; CUDA allocator peaks and sampled RSS are different measures.

### Data-only benchmarks and composite scores

| CLI stage | Calculation |
| --- | --- |
| `accuracy` | Configured sum/per-character/per-token ranking and tie handling; optional paired accuracy retention |
| `perplexity` | Configured loss-log base and token-weighted or mean-window aggregation |
| `inference` | Latency statistics, explicit throughput aggregation, memory/storage/parameter/MAC summaries |
| `quantization_cost` | Repetition timing statistics and observed maximum memory |
| `slmq_perf` | Configured aggregate of paired accuracy ratios and optional PPL ratio |
| `slmq_infer` | Configured aggregate of memory, model-size and throughput/inverse-MAC ratios |
| `slmq_quant` | Configured time/memory normalization against the selected method cohort |

Each input role maps to a physical CSV header in YAML. The producer must use the
configured units; column remapping does not convert them. Cohort completeness,
protocol IDs, baseline, task splits and aggregation choices are validated. There
is no invented FP16 quantization cost. `zero_baseline: error` is strict;
`record_null` preserves undefined ratios/composites with explicit status and does
not remove the affected dataset.

`configs/retention_benchmark.yaml` demonstrates paired saved-result calculations.
`configs/cpu_proxy_benchmark.yaml` uses the same calculators with an explicitly
selected `max_end_process_rss_proxy` measure. Its scores are labelled
`slmq_infer_cpu_proxy` / `slmq_quant_cpu_proxy`, and GPU fields stay separate.
The GPU measure is `cuda_allocator_peak`. CPU proxies are not paper GPU scores.

### Checks and contribution conventions

```bash
python -m pip install -r requirement-dev.txt
bash scripts/smoke_all.sh
# A focused module check, for example:
bash scripts/smoke_all.sh quantization_experiment
```

The full check runs tests, Ruff format/lint, strict mypy and shell syntax checks.
Real SDK/model checks are separate `scripts/check_*_real.py` entry points; inspect
`--help` and supply compatible runtime/config/input files. Fixtures validate
contracts and arithmetic; they do not establish hardware execution.
Keep changes modular and commits focused. Commit messages use one specific
subject line, a blank line, then a brief description including relevant validation.
See [Milestones](MILESTONES.md) for recorded runs and untested coverage.

## End-to-end flow

1. Read the single YAML and select `run.model`, `run.modules` and any variant cases.
2. Prepare the selected pinned quantizer source when requested. Acquire/reuse the
   full checkpoint and shared datasets; validate the configured input columns.
3. Select full weights or a native quantized artifact. For quantization, load fresh
   full weights, calibrate/optimize, return typed measurements, and let the pipeline
   save the artifact and completed invocation row. Later stages restore from disk.
4. The controller yields entries one at a time. Each experiment returns one typed
   result with its observer readings; the pipeline writes that completed call.
5. Separate benchmark stages read the saved CSVs and write summary CSVs. Paired
   scores read matching baseline/variant summaries; their computation needs no LLM.

```mermaid
flowchart LR
    C[Single YAML] --> P[Pipeline runner]
    P --> I[Shared model and dataset files]
    I --> Q[Optional calibration and quantization]
    Q --> A[Native checkpoint files]
    I --> L[Load selected model]
    A --> L
    L --> E[One-entry experiments and observer]
    E --> R[Per-call CSVs and environment sidecars]
    R --> B[Saved-data benchmarks]
    B --> S[Summary and composite CSVs]
```

`configs/all_quantizers_cpu_smoke.yaml` runs the six quantized cases serially for
its selected model. Each generated case is an independent production CLI run;
FP16 can be a separate matrix case. To compare another model, select it in a
complete preset with the corresponding model definition and use separate results.

Typical configured matrix output:

```text
<top_level_path>/
  inputs/models/full/<model>/
  inputs/datasets/<dataset>/
  vendor/<quantizer>/
  runs/<variant>/
    config.yaml
    pipeline.log
    experiments/*.csv
    experiments/*_environment.csv
    checkpoints/repetition_<n>/checkpoint/
    benchmarks/*.csv
```

Paths are configuration choices, not hardcoded requirements. For a single variant,
the same stages can write directly under its selected root. Run an individual
experiment with `--modules experiment_accuracy`, or calculate only saved-data
summaries with `--modules accuracy perplexity inference quantization_cost` when
the matching source files exist. Existing checkpoints/data can be reused without
rerunning their producers. Research runs must preserve comparable protocol,
calibration, inference and scoring settings across the selected model variants.

### Docker CUDA suite flow

`scripts/smoke_cuda.sh` uses the single shared GPU image and the selected YAML.
`cuda_smoke.models` expands into separate production CLI invocations, one model
at a time; each model's matrix runs FP16 and configured quantized variants in
isolated processes. Acquired model/dataset files are shared on disk.

The preflight runs actual CUDA matmul and compiled Hadamard forward/backward
kernels and records the driver/runtime/device information. The normal production
stages then acquire inputs, quantize, reload native checkpoints, execute bounded
accuracy/PPL/inference/cost experiments and write their observed results. A fresh
process checks each selected model's restored CUDA placement and saved GPU
observations. No CPU fallback or CPU-memory proxy is accepted by this suite.

Benchmark-only CLI invocations calculate paired quality/inference composites and
separate quantization-cost cohorts for each configured weight width. Configured
small task subsets and undefined zero-baseline scores retain those meanings;
a successful smoke is integration evidence, not paper-scale research validation.

Under the mounted results folder, `run/` contains shared `inputs/`, per-model
`runs/<variant>/`, native checkpoints, per-call/environment CSVs, case validation
reports, comparison configs and comparison CSVs. The suite writes
`cuda_smoke_passed.json` only after all configured stages and audits return
successfully. Build and suite logs are outside `run/`. All intermediates remain.

The host requires Linux, a compatible NVIDIA driver and Docker GPU access through
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
CUDA 13 minor-version compatibility requires R580 or newer; see the
[NVIDIA release notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/).
The preflight must still establish compatibility on the actual node.

### One-shot model diagnostics

Run `CUDA_SMOKE_DEBUG=1 bash scripts/smoke_cuda.sh /absolute/fresh/output_folder`
on the NVIDIA node. The single `scripts/debug_cuda.py` diagnostic uses the same
image, YAML, production stages and bounded model inputs. It independently tests
both model families, FP16 and every configured quantizer/width, checkpoint reload,
prompt generation, accuracy/PPL/inference and saved-data calculations. Generated
text is saved in each case's `generation/response.json`. Independent experiments and
cases continue after failures; dependent consumers/comparisons are explicitly
blocked when their inputs are incomplete. It exits nonzero for any failed or
blocked check and never overwrites an existing `run/` directory.

Read top-level `tests.log` for build output, progress and failure summaries, and
`run/diagnostics.json` for every check's status and log path. Each case has
phase folders containing the exact config, `pipeline.log`, and
`training_trace.jsonl`. Traces capture actual optimizer steps, AMP scaler skips
and scale changes, gradient finiteness, and clipping factors before/after updates
and FP16 conversion. Upstream INFO loss/gradient messages remain in the logs.
All checkpoints and per-call CSVs remain available. Instrumentation synchronizes
GPU reads and adds overhead: these outputs are diagnostics, not research timing
or memory results. The regular smoke path remains uninstrumented.

For the focused quantization test, use `CUDA_SMOKE_DEBUG=mini` instead of `1`.
The same YAML's `cuda_mini` selects models/variants, repetitions and anomaly
detection. Defaults select only SmolLM OmniQuant W8A8/W4A8 with one calibration
invocation each and the original AMP settings. Autograd anomaly detection reports
the forward operation responsible for a NaN backward failure. Both cases are
attempted independently. Successful artifacts are reloaded without inference;
there are no accuracy/PPL/inference/generation or benchmark runs. `tests.log`,
per-case traces and `diagnostics.json` are retained as in the full diagnostic.
