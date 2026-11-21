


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
bash scripts/run.sh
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

Actual model inference, quantization, system sampling, benchmark calculations,
file validation, loading, and saving still need implementation. The diagram
describes the intended architecture.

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



