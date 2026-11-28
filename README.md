# CSCI-567-Group-Project
CSCI-567-Project


Team members:
Shraddha Khanapur - skhanapu@usc.edu
Abishek Nair - naira@usc.edu
Tushar Agarwal - agarwalt@usc.edu
Tony Wu - tzwu@usc.edu


## How to run

Run commands from the repository root. One PyYAML config controls stage selection,
paths, models, dataset/CSV column mappings, quantization settings and observation.
`--modules` overrides `run.modules` for that invocation.

For local acquisition and saved-data benchmarking:

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/run.sh --config configs/acquisition.yaml --modules model datasets verify
```

Model execution also needs the optional runtime in
[requirements-model-loading.txt](environment/requirements-model-loading.txt).
Quantizers additionally use [requirements-quantization.txt](environment/requirements-quantization.txt)
and their pinned compatibility sources. The shared `quantization` Docker target
installs the patched SmoothQuant package and compiles the pinned Hadamard extension;
OmniQuant/SpinQuant source preparation is an explicit pipeline stage, and CUDA
source trees are also prepared in the image at build time. Installing
only `requirements.txt` does not install a model/quantization runtime.

```bash
# Existing compatible model/quantization runtime: select one config and its stages.
python -m src.pipeline_runner --config configs/qwen_omniquant_cpu_smoke.yaml
# Existing inputs/checkpoint: run just one experiment.
python -m src.pipeline_runner --config configs/acquisition.yaml --modules experiment_accuracy
# Saved CSVs: calculate without loading an LLM or using a GPU.
python -m src.pipeline_runner --config configs/retention_benchmark.yaml
```

For Docker, `bash setup.sh` detects the host and installs Docker where supported;
`bash setup.sh --check` only inspects it. On the Linux node, build the shared image:

```bash
docker build --target quantization -t csci567-quantization .
```

For the complete node smoke, the wrapper builds that image and runs its single
config through the production pipeline:

```bash
bash scripts/smoke_cuda.sh /absolute/writable/output_folder
# Optional config-only inspection; performs no GPU execution:
python -m scripts.check_cuda_pipeline_real --config configs/all_quantizers_cuda_smoke.yaml --plan
```

`configs/all_quantizers_cuda_smoke.yaml` selects the models, independent variants,
record/calibration limits, paths, observation and score settings. Use a fresh
output folder; all intermediate files are retained. Alternatively, bind a
writable results folder and selected YAML when invoking the image directly.
Use the same built image for baseline and quantized comparisons. Docker still
requires host NVIDIA driver/container-runtime access for GPU work. It does not
install that driver. CPU presets select CPU explicitly.

## Environment and dependencies

| Dependency | Shared quantization image | Local CPU diagnostic |
| --- | --- | --- |
| Python | 3.11.14 | 3.11.18 used for local checks |
| Torch | 2.9.1, cu130 build | 2.9.1, CPU build |
| CUDA toolkit | 13.0.2 | Not used |
| Transformers | 4.44.2 | 4.44.2 |
| Accelerate | 0.34.2 | 0.34.2 |
| Datasets | 2.20.0 | 2.20.0 |
| PyYAML | 6.0.3 | 6.0.3 |
| Pydantic | 2.14.2 declared in requirements | Same declared requirement |
| Ruff / mypy | Development tools: 0.17.3 / 2.4.1 | Same declared requirements |

All direct pins are in [requirements.txt](requirements.txt),
[requirement-dev.txt](requirement-dev.txt) and [environment/](environment/).
The CUDA base digest and Python source checksum are in [Dockerfile](Dockerfile).
The image records resolved packages in `/opt/quantization-environment.txt`.
Transitive dependencies and apt packages are not a complete rebuild lock; reuse
the same image and retain its recorded environment for comparisons.

## What is not yet ready

- The Docker image and actual NVIDIA execution have not been validated on the
  target node. CUDA measurements are not established by CPU tests.
- CUDA implementations and the Docker node smoke suite are present on this
  branch, but CUDA kernels, OmniQuant AMP, SpinQuant BF16 learning and real GPU
  allocator/composite values remain untested until that suite passes.
- Full calibration, full datasets, long measurement runs and the larger configured
  model need research-scale execution. Tiny CPU checks do not establish conclusions.
- The selected quantizers evaluate quantization numerics using floating tensors.
  Packed integer deployment, integer speedups and integer checkpoint compression
  are not provided by these accuracy backends.

Validation history and completed checks belong in [Milestones](docs/MILESTONES.md).
Paper ambiguities and our explicit choices are in [Methodology](docs/METHODOLOGY.md).

# Paper: SLMQuant: Benchmarking Small Language Model Quantization for Practical Deployment
The topic in our course this paper relates to is language modeling. This claim this paper makes is that quantization methods (for improved model efficiency) used for Large Language Models (LLMs) are not effective on Small Language Models (SLMs) due to differences in architecture. The paper introduces SLMQuant as a benchmark to evaluate the effectiveness of quantization on SLMs and applies it with three different quantization techniques on two different SLMs.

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

The original scaffold separates responsibilities through common base interfaces.
The interface overview and dummy example below describe that scaffold. Production
implementations are explained afterward; pipeline runners own their file I/O.

| Component | Responsibility |
| --- | --- |
| `BaseQuantizer` | Quantizes a loaded model and returns its saved location. |
| `BaseModelRunner` | Runs inference and returns a `ModelOutput` containing the response and token usage. |
| `BaseObserver` | Collects timestamped CPU, memory, and optional GPU measurements between `start()` and `stop()`. |
| `BaseExperiment` | Defines how a model runs against one benchmark entry and yields the result. |
| `BaseBenchmark` | Calculates scores from supplied results and any required reference data, independently of model execution. |
| `Controller` | Selects implementations, coordinates execution and observation, and attaches run IDs. Production pipeline runners own loading and saving. |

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

**Note:** This is the dummy example's in-memory representation. Production
experiments use one flat CSV row per completed call, including its observer
readings. See the module implementation guide below.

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

The original project metric outline follows. Exact implemented measurements and
paper interpretation differences are documented in [Methodology](docs/METHODOLOGY.md).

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
bash scripts/smoke_quantization_experiment.sh
```

The full check runs tests, Ruff format/lint, strict mypy and shell syntax checks.
Real SDK/model checks are separate `scripts/check_*_real.py` entry points; inspect
`--help` and supply compatible runtime/config/input files. Fixtures validate
contracts and arithmetic; they do not establish hardware execution.
Keep changes modular and commits focused. Commit messages use one specific
subject line, a blank line, then a brief description including relevant validation.
See [Milestones](docs/MILESTONES.md) for recorded runs and untested coverage.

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
