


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

**Note:** This is the current in-memory representation and can change later.
For example, measurements could be saved as separate rows linked by `run_id`.
The file format and serialization of timestamps and metric objects are still
to be decided.

### Current Status

Dummy implementations are available for quantization, model running,
observation, experiments, and benchmarks. They exercise the interfaces and
controller wiring using synthetic results. The dummy experiment currently
yields results without invoking the model runner; the runner can be exercised
separately.

Actual model inference, quantization, system sampling, and benchmark calculations
still need implementation. Model downloading, shared dataset loading/saving, and
input preflight validation are implemented in the acquisition module below.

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

The commented `configs/acquisition.yaml` includes the two model sizes named in
SLMQuant's main tables plus a proposed SmolLM-1.7B extension. It defines all six
shared datasets and their experiment-specific column mappings. The first module
configures acquisition and input verification only; execution/quantization config
will be added alongside those implementations.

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
