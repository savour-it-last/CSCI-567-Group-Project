# Implementation and validation milestones

This document records implementation history and checks. The README describes
current usage and module behavior; statements about an earlier milestone do not
limit later implementations. Git history retains the complete earlier README.
The original project README is available with `git show bad4191:README.md`.

## Scaffold and acquisition

- `bad4191`: original project README, architecture, model/dataset links and metrics outline.
- `e8b8ab9`: model/dataset acquisition and Docker setup.
- `1a3f563`: acquisition runner/validator class organization.
- `ff6fa83`: shared config-driven Hugging Face checkpoint loading.

Model download, full-checkpoint loading and short CPU forwards were exercised for
SmolLM-135M and Qwen2.5-0.5B. User-run M5 checks additionally loaded and generated
with both models on MPS; Qwen offline reuse/fresh loading was checked. Those MPS
runs do not validate the later quantization backends or observer on MPS.

## Saved-data calculators and observed experiments

- `fa64d04`, `cb540ce`: accuracy calculator, CSV storage and configured column mappings.
- `2515ee2`: perplexity calculator.
- `f1e1e4e`: inference calculator.
- `b01f6bf`: quantization-cost calculator.
- `59fc03e`, `85dc5d5`, `b3fcb4c`: performance, inference and quantization composites.
- `ef6904d`: resumable per-choice accuracy execution.
- `d712507`: resumable perplexity execution.
- `a8da794`: typed quantization-cost interface before real quantizers were registered.
- `8d2beb9`: observed/resumable experiments integrated into main.

The old statement "no registered real quantizer" belonged to `a8da794`. It is no
longer the implementation status. Interface fixtures still check unsupported
backend rejection, but supported methods dispatch real implementations.

Observed experiment checks include one-record limits, partial-question recovery,
completed-call skipping, fresh baseline repetition loading, failure/retry behavior,
native artifact checks and data-only benchmark handoff. Pretrained CPU cases used
actual model calls. Fixture arithmetic tests remain distinct from those runs.

## Real CPU quantization

| Commit | Implementation |
| --- | --- |
| `a1a3b47` | SmoothQuant conversion, native restoration and common runtime definition |
| `6a572f0` | SmoothQuant W8A8/W4A8 precision correction |
| `9936201` | Fresh-download, one-config SmoothQuant production flow |
| `731e322` | SpinQuant CPU production backend |
| `1e2a60e` | OmniQuant CPU production backend |
| `ee3b7a5` | Serial production matrix from one config |
| `ab35156` | Qwen OmniQuant CPU support |
| `f28989b` | Qwen SpinQuant CPU support |

The six-case SmolLM run started with fresh model/dataset acquisition and produced
132 observed calls, 12 native artifacts and 24 base-summary CSVs. Both widths of
all three quantizers passed accuracy, perplexity, inference and cost experiments.
Independent saved-data calculations and the pinned source-weight checksum passed.

Qwen validation added a full-precision reference and both widths for every method.
OmniQuant/SpinQuant used fresh acquisitions; SmoothQuant reused the verified Qwen
inputs. The seven Qwen cases produced 152 observed calls and 12 native artifacts.
Nonzero-bias/GQA/RoPE equivalence checks passed. SpinQuant additionally passed exact
Paley-76 orthogonality and online-versus-folded rotation checks.

These are short production integration checks: three questions/windows/measured
forwards, two independent quantizations per quantized case and tiny optimization
limits. They are not paper-scale accuracy, latency or memory conclusions.

## Paired scores and explicit CPU proxies

- `13d8f36`: configurable null/status reporting for zero-reference retention.
- `82b6040`: paired saved-result scoring and benchmark-only preset.
- `191184b`: explicitly labelled CPU endpoint-RSS proxy composites.
- `9a540b6`: CPU quantization/scoring merged into main.
- `97e0626`: CPU proxy follow-up merged into main, before CUDA work.

Across both model families, the paired cohort contains 14 cases, 304 observed
calls and 24 native quantized artifacts. Saved-data calculations produced 28
accuracy rows, 14 PPL rows and 24 performance rows, independently verified.
Eighteen performance scores are defined. Six SmolLM sum-scoring composites are
explicitly undefined because the tiny FP16 reference scored zero; no input was
changed and no component was dropped to hide that result.

The same saved observations produced 12 inference CPU-memory proxy scores and 12
quantization CPU-memory proxy scores. Independent endpoint-RSS selection and
composite arithmetic checks passed without Torch installed. GPU fields remained
empty. These proxies are not GPU allocator peaks or within-call RSS peaks.

The CPU proxy integration passed 142 tests, Ruff lint/format, strict mypy and shell
syntax checks. Per-commit messages record the earlier check counts and scope.

## Validation not established by these runs

- Actual NVIDIA kernels, CUDA/AMP/BF16 learning, device timing and allocator peaks.
- Docker image builds/execution and compatibility with the eventual host driver.
- Full calibration, complete datasets, long measurement protocols and larger models.
- Packed-integer deployment, integer-kernel acceleration or integer storage savings.

CUDA work is isolated on its own feature branch. The history below describes that
unmerged implementation; it does not turn CPU checks into GPU validation.


## CUDA implementation branch

CPU quantization/scoring and the CPU proxy follow-up were merged into `main`
before `feature/cuda_quantization` was created.

| Commit | Implementation |
| --- | --- |
| `593612b` | OmniQuant CUDA object/patch and shared native artifact boundary |
| `69865d7` | SpinQuant CUDA object, compiled Hadamard use and explicit training policy |
| `5501822` | Common Docker source preparation and full production-CLI node smoke suite |

Pinned CUDA patches applied cleanly to fresh source checkouts. Qwen wrapper algebra
with the OmniQuant CUDA patch passed on CPU. Real CPU-only Torch rejected a CUDA
request before model loading. New pretrained Qwen CPU regressions passed for both
native methods through the shared code: conversion, native save/reload, one
question/window, inference and all four summaries.

The branch's final code checks passed 151 tests, Ruff lint/format, strict mypy on
101 source files and shell syntax. Config-only smoke checks verified model/variant
paths, baseline pairing, separate width cohorts and rejection of CPU proxies.
They explicitly performed no GPU execution.

Docker builds/runs, compiled CUDA kernels, OmniQuant AMP, SpinQuant BF16 learning,
actual GPU allocator values and node compatibility remain untested. The node
smoke suite is prepared for the user to run once hardware is available. The CUDA
branch is not GPU-validated or merged on the strength of these local checks.
