# CSCI-567-Group-Project
CSCI-567-Project


Team members:
Shraddha Khanapur - skhanapu@usc.edu
Abishek Nair - naira@usc.edu
Tushar Agarwal - agarwalt@usc.edu
Tony Wu - tzwu@usc.edu


## How to run

From the repository root, for acquisition and saved-data benchmarking:

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/run.sh --config configs/acquisition.yaml --modules model datasets verify
```

One YAML controls the run. `--modules` overrides its selected stages. Model and
quantization execution need the optional runtime; see [setup](docs/SETUP.md).

On the Linux NVIDIA node, build and run the Docker smoke suite:

```bash
bash scripts/smoke_cuda.sh /absolute/writable/output_folder
```

For [all-case model/quantization diagnostics](docs/IMPLEMENTATION.md#one-shot-model-diagnostics),
prefix that command with `CUDA_SMOKE_DEBUG=1`; build and test output is saved in `tests.log`.

## Fixed accuracy subsets

After downloading the five source datasets, create the shared evaluation subset:

```bash
python -m src.pipeline_runner --config configs/acquisition.yaml --modules dataset_subset
python -m unittest scripts.check_dataset_subset -v
```

`dataset_subsets` in the same YAML sets the seed, output folder, split and size
per dataset; MMLU additionally stratifies by subject. The example selects 1,000
questions per dataset with seed 42. Each `<output_path>/<dataset>/`
contains a saved Hugging Face DatasetDict and `selection.json` with source
revision/config, fingerprint, original row positions, full-run entry IDs and
selected-row hashes. It also records the Python version and sampling algorithm.
The source columns remain unchanged; configurable `source_row_index` (zero-based)
and `source_entry_id` columns trace each selected question back to the full split
and its result CSV. Repeated HellaSwag IDs use their original full-split suffix,
even when the first occurrence is absent from the subset.
Matching artifacts warn and skip; changed
settings or invalid artifacts raise instead of overwriting. No LLM is needed.

Experiments read this shared subset when the full-sweep launcher receives
`--accuracy-subsets-root /data/datasets_subset`. It validates the selection
manifests and uses `source_entry_id` to preserve full-split question identities.
See [full experiments](docs/FULL_EXPERIMENTS.md) for saved-checkpoint execution.

## Required versions

Shared image: Python **3.11.14**, Torch **2.9.1/cu130**, CUDA **13.0.2**,
Transformers **4.44.2**, Accelerate **0.34.2**, Datasets **2.20.0**.
Local CPU diagnostics use Python **3.11.18** and CPU Torch **2.9.1**.
Other pins: [requirements](requirements.txt), [development tools](requirement-dev.txt),
[model/quantizer dependencies](environment/requirements-quantization.txt).
Use the same built image for compared runs. [Environment details](docs/SETUP.md).

## Not yet ready

These floating accuracy backends do not provide packed-integer deployment or
establish integer speed/storage savings. The saved five-model GPU evaluation
contains one unresolved original FP16 perplexity failure; numerical adjustments
and configuration differences are documented in the
[configuration audit](docs/CONFIGURATION_AUDIT.md). The separate SDPA sensitivity
check does not replace that failed result. This validation does not establish
full-dataset accuracy or repeatability across quantizer optimization seeds.

## Numerical stability callouts

- **Qwen2.5-1.5B:** historical failures included OmniQuant optimization loss,
  invalid SmoothQuant checkpoints, and FP16 inference NaNs. Recovery used FP32
  OmniQuant preparation with lower learning rates, regenerated SmoothQuant
  checkpoints with SDPA calibration, and stable evaluation attention. The later
  saved cohort has all 42 accuracy/perplexity jobs completed; the teammate's
  failure report predates that confirmation.
- **SmolLM2-360M SmoothQuant W8A8:** the completed adjusted evaluation uses SDPA for both
  the quantized model and its FP16 baseline. Weights, quantization/calibration,
  prompts and data stay fixed: five shared 1,000-question accuracy subsets and
  full WikiText2 perplexity. Original eager results and the failure are retained
  separately.

These are disclosed implementation adjustments, not remedies specified by the
paper. Keep the chosen evaluation policy consistent across compared experiments;
future inference measurements must use it too. Historical quantization costs
retain their actual preparation settings. See the
[configuration audit](docs/CONFIGURATION_AUDIT.md) for exact differences and paths.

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

| Module | What it does |
| --- | --- |
| Config and pipeline | Loads typed PyYAML settings, selects stages, and owns file reads/writes. |
| Acquisition/loading | Separate model/dataset downloaders; one shared HF loader for both model families. |
| Quantization | Config selects SmoothQuant, OmniQuant or SpinQuant; pipelines save/restore native artifacts and record real invocation costs. |
| Experiments/controller | One entry returns one typed result; the controller generates entries and attaches observations. |
| Observer | Captures call boundaries and configured periodic metrics; the pipeline writes flat CSV rows and environment sidecars. |
| Benchmarks | Read saved records and calculate summaries/composites without an LLM. |

[Implementation and configuration details](docs/IMPLEMENTATION.md) ·
[Paper/measurement conventions](docs/METHODOLOGY.md) ·
[Validation milestones](docs/MILESTONES.md)

## End-to-end flow

1. Read one config; acquire or reuse the selected model and shared datasets.
2. Load full weights or calibrate/quantize and save a native checkpoint.
3. Run each experiment entry with its observer; persist each completed call immediately.
4. Read the saved CSVs to calculate benchmarks and paired composite scores.

Stages exchange files. Matching saved checkpoints/results can be reused; selected
modules can run independently. Matrix cases run serially in separate processes.
[Full flow and output layout](docs/IMPLEMENTATION.md#end-to-end-flow).
