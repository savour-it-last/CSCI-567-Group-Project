# Saved accuracy results

Each source task has 1,000 questions, for 5,000 question evaluations per condition.
These are sampled-subset results, not complete source-split accuracies.
Original and adjusted cohorts remain separate; see the [configuration audit](CONFIGURATION_AUDIT.md).

## Metric definitions

- Accuracy = correct answers / evaluated questions.
- Drop (pp) = baseline accuracy minus quantized accuracy, in percentage points. A negative drop is a gain.
- Pooled retention (%) = 100 × total quantized correct / total baseline correct.
- Mean task retention averages the five separate accuracy ratios; it can differ from pooled retention and exceed 100%.
- SLMQ_perf is the project's separately documented RMS/inverse-perplexity interpretation, not either pooled accuracy statistic.

Sum scoring and per-character scoring use the same saved choice log probabilities with different length normalization.
The tables below use pooled accuracy/retention. The before/after figures are independently recomputed from saved summaries.
Machine-readable counts, statistics and source hashes: [accuracy_summary.json](results/accuracy_summary.json).

## Original cohort: W4A8, sum scoring

| Model | Method | Baseline accuracy (%) | Quantized accuracy (%) | Drop (pp) | Pooled retention (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | SmoothQuant | 44.88 | 39.88 | 5.00 | 88.86 |
| SmolLM2-135M | OmniQuant | 44.88 | 42.72 | 2.16 | 95.19 |
| SmolLM2-135M | SpinQuant | 44.88 | 37.14 | 7.74 | 82.75 |
| SmolLM2-360M | SmoothQuant | 49.92 | 44.90 | 5.02 | 89.94 |
| SmolLM2-360M | OmniQuant | 49.92 | 47.12 | 2.80 | 94.39 |
| SmolLM2-360M | SpinQuant | 49.92 | 38.32 | 11.60 | 76.76 |
| Qwen2.5-0.5B | SmoothQuant | 47.56 | 41.28 | 6.28 | 86.80 |
| Qwen2.5-0.5B | OmniQuant | 47.56 | 44.74 | 2.82 | 94.07 |
| Qwen2.5-0.5B | SpinQuant | 47.56 | 42.94 | 4.62 | 90.29 |
| SmolLM2-1.7B | SmoothQuant | 58.12 | 45.48 | 12.64 | 78.25 |
| SmolLM2-1.7B | OmniQuant | 58.12 | 53.84 | 4.28 | 92.64 |
| SmolLM2-1.7B | SpinQuant | 58.12 | 40.14 | 17.98 | 69.06 |
| Qwen2.5-1.5B | SmoothQuant | 55.80 | 49.78 | 6.02 | 89.21 |
| Qwen2.5-1.5B | OmniQuant | 55.80 | 52.44 | 3.36 | 93.98 |
| Qwen2.5-1.5B | SpinQuant | 55.80 | 52.36 | 3.44 | 93.84 |

## Original cohort: W8A8, sum scoring

| Model | Method | Baseline accuracy (%) | Quantized accuracy (%) | Drop (pp) | Pooled retention (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | SmoothQuant | 44.88 | 44.42 | 0.46 | 98.98 |
| SmolLM2-135M | OmniQuant | 44.88 | 44.76 | 0.12 | 99.73 |
| SmolLM2-135M | SpinQuant | 44.88 | 44.74 | 0.14 | 99.69 |
| SmolLM2-360M | SmoothQuant | 49.92 | 49.70 | 0.22 | 99.56 |
| SmolLM2-360M | OmniQuant | 49.92 | 50.00 | -0.08 | 100.16 |
| SmolLM2-360M | SpinQuant | 49.92 | 49.68 | 0.24 | 99.52 |
| Qwen2.5-0.5B | SmoothQuant | 47.56 | 47.04 | 0.52 | 98.91 |
| Qwen2.5-0.5B | OmniQuant | 47.56 | 47.36 | 0.20 | 99.58 |
| Qwen2.5-0.5B | SpinQuant | 47.56 | 47.60 | -0.04 | 100.08 |
| SmolLM2-1.7B | SmoothQuant | 58.12 | 55.14 | 2.98 | 94.87 |
| SmolLM2-1.7B | OmniQuant | 58.12 | 57.46 | 0.66 | 98.86 |
| SmolLM2-1.7B | SpinQuant | 58.12 | 57.92 | 0.20 | 99.66 |
| Qwen2.5-1.5B | SmoothQuant | 55.80 | 56.04 | -0.24 | 100.43 |
| Qwen2.5-1.5B | OmniQuant | 55.80 | 55.20 | 0.60 | 98.92 |
| Qwen2.5-1.5B | SpinQuant | 55.80 | 55.70 | 0.10 | 99.82 |

## Original cohort: W4A8, per_character scoring

| Model | Method | Baseline accuracy (%) | Quantized accuracy (%) | Drop (pp) | Pooled retention (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | SmoothQuant | 45.60 | 41.02 | 4.58 | 89.96 |
| SmolLM2-135M | OmniQuant | 45.60 | 43.50 | 2.10 | 95.39 |
| SmolLM2-135M | SpinQuant | 45.60 | 38.46 | 7.14 | 84.34 |
| SmolLM2-360M | SmoothQuant | 53.00 | 48.12 | 4.88 | 90.79 |
| SmolLM2-360M | OmniQuant | 53.00 | 50.32 | 2.68 | 94.94 |
| SmolLM2-360M | SpinQuant | 53.00 | 39.34 | 13.66 | 74.23 |
| Qwen2.5-0.5B | SmoothQuant | 48.58 | 42.94 | 5.64 | 88.39 |
| Qwen2.5-0.5B | OmniQuant | 48.58 | 46.98 | 1.60 | 96.71 |
| Qwen2.5-0.5B | SpinQuant | 48.58 | 45.90 | 2.68 | 94.48 |
| SmolLM2-1.7B | SmoothQuant | 61.02 | 49.16 | 11.86 | 80.56 |
| SmolLM2-1.7B | OmniQuant | 61.02 | 57.90 | 3.12 | 94.89 |
| SmolLM2-1.7B | SpinQuant | 61.02 | 42.14 | 18.88 | 69.06 |
| Qwen2.5-1.5B | SmoothQuant | 58.18 | 52.06 | 6.12 | 89.48 |
| Qwen2.5-1.5B | OmniQuant | 58.18 | 55.80 | 2.38 | 95.91 |
| Qwen2.5-1.5B | SpinQuant | 58.18 | 53.72 | 4.46 | 92.33 |

## Original cohort: W8A8, per_character scoring

| Model | Method | Baseline accuracy (%) | Quantized accuracy (%) | Drop (pp) | Pooled retention (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | SmoothQuant | 45.60 | 45.54 | 0.06 | 99.87 |
| SmolLM2-135M | OmniQuant | 45.60 | 45.98 | -0.38 | 100.83 |
| SmolLM2-135M | SpinQuant | 45.60 | 45.62 | -0.02 | 100.04 |
| SmolLM2-360M | SmoothQuant | 53.00 | 52.56 | 0.44 | 99.17 |
| SmolLM2-360M | OmniQuant | 53.00 | 52.88 | 0.12 | 99.77 |
| SmolLM2-360M | SpinQuant | 53.00 | 52.68 | 0.32 | 99.40 |
| Qwen2.5-0.5B | SmoothQuant | 48.58 | 48.06 | 0.52 | 98.93 |
| Qwen2.5-0.5B | OmniQuant | 48.58 | 47.96 | 0.62 | 98.72 |
| Qwen2.5-0.5B | SpinQuant | 48.58 | 48.50 | 0.08 | 99.84 |
| SmolLM2-1.7B | SmoothQuant | 61.02 | 59.06 | 1.96 | 96.79 |
| SmolLM2-1.7B | OmniQuant | 61.02 | 60.76 | 0.26 | 99.57 |
| SmolLM2-1.7B | SpinQuant | 61.02 | 61.00 | 0.02 | 99.97 |
| Qwen2.5-1.5B | SmoothQuant | 58.18 | 58.24 | -0.06 | 100.10 |
| Qwen2.5-1.5B | OmniQuant | 58.18 | 57.82 | 0.36 | 99.38 |
| Qwen2.5-1.5B | SpinQuant | 58.18 | 58.02 | 0.16 | 99.72 |

## Separate adjusted SmolLM2-360M SmoothQuant W8A8 pair

Both conditions use SDPA and FP16. Checkpoint/calibration are unchanged. All ten accuracy jobs and the saved-data calculators passed.

| Scoring | Baseline accuracy (%) | Quantized accuracy (%) | Drop (pp) | Pooled retention (%) | Mean task retention (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| sum | 49.90 | 49.78 | 0.12 | 99.76 | 100.22 |
| per_character | 53.00 | 52.36 | 0.64 | 98.79 | 98.94 |

With sum scoring the baseline has 2,495 correct answers and the quantized model has 2,489 out of 5,000.
MMLU improves from 27.9% to 29.1%, so its larger relative gain helps the mean of ratios despite the net six-answer loss.
The conditional 95% interval for mean task retention is 98.91–101.59%; this does not establish an improvement.
Per-character mean task retention has interval 97.86–100.05%. These intervals do not apply to the pooled statistic.
Both models also completed 148 WikiText2 windows (302,956 scored tokens): baseline perplexity 11.4724, quantized 11.6770.

## Observations and limits

- At the small 135M/0.5B pair, SmolLM loses less accuracy under W4A8 SmoothQuant/OmniQuant, but more under SpinQuant.
- At the larger 1.7B/1.5B pair, SmolLM starts stronger but loses more under SmoothQuant/SpinQuant. Qwen has higher relative retention on all five tasks for those two methods; the direction survives per-character scoring.
- Large-pair OmniQuant is mixed: SmolLM has higher retention on four tasks and higher mean absolute final accuracy, while Qwen's MMLU gain lifts its aggregate retention.
- W8A8 is mostly near baseline, with SmolLM2-1.7B SmoothQuant degradation visible under both scoring rules.
- Qwen1.5B preparation learning rates/precision and attention policy differ as disclosed. No independent optimization-seed repeats were run; these results do not isolate architecture as a cause.
- Historical numerical errors are distinct from predictive-quality loss; the original 360M failure remains preserved.

## Provenance and verification

Original cohort: 175 completed accuracy jobs and 34/35 completed perplexity jobs, with the original 360M SmoothQuant W8A8 eager perplexity failure retained.
Separate adjusted cohort: ten accuracy jobs, 35,990 saved choice calls, and two completed full-corpus perplexity conditions.
Source IDs, context, continuations, references, finite scores, FP16/CUDA observations and both scoring calculations were checked.
All 30 quantized artifact recipes match their saved preparation YAMLs. Data-only replay was verified without Torch installed.
The shared local handoff contains raw CSVs, configs, subset selection manifests, environment sidecars, code and checksums; model weights are excluded.
The JSON source paths below are relative to that handoff, not absolute paths on the author's machine.
