# Setup and environment details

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
[requirements-model-loading.txt](../environment/requirements-model-loading.txt).
Quantizers additionally use [requirements-quantization.txt](../environment/requirements-quantization.txt)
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

All direct pins are in [requirements.txt](../requirements.txt),
[requirement-dev.txt](../requirement-dev.txt) and [environment/](../environment/).
The CUDA base digest and Python source checksum are in [Dockerfile](../Dockerfile).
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

Validation history and completed checks belong in [Milestones](MILESTONES.md).
Paper ambiguities and our explicit choices are in [Methodology](METHODOLOGY.md).
