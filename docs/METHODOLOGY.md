# Measurement and reproduction conventions

The reference is [SLMQuant](https://arxiv.org/html/2511.13023v1). This document
separates explicit implementation choices from details the paper does not fix.
YAML contains the actual values for each run; small smoke presets intentionally
use smaller calibration/record/optimization limits than research configurations.

## Quantization scope

All three methods evaluate quantization numerics using floating tensors. Rounded
weights and activations are dequantized for floating execution. These native
artifacts do not establish packed integer storage or accelerated integer kernels.
Measured bytes, latency and memory describe the concrete implementation used.

| Method | Supported setting | Weight symmetry | Activation symmetry |
| --- | --- | --- | --- |
| SmoothQuant | W8A8 or W4A8 | Symmetric | Symmetric |
| OmniQuant | W8A8 or W4A8 | Asymmetric | Symmetric |
| SpinQuant | W8A8 or W4A8 | Asymmetric | Asymmetric |

These paper precision/symmetry choices take precedence over conflicting notebook
smoke recipes or upstream defaults. Other algorithm parameters are explicit in
YAML. The paper does not provide pinned adaptations, every calibration parameter,
or an identical reproducible kernel/export stack for these model families.

Pinned sources and versioned compatibility patches:

- [SmoothQuant c61476d](https://github.com/mit-han-lab/smoothquant/tree/c61476d728e42ae0d8a35e7e78494edcac3237b5): Qwen2 dispatch and selectable 4/8-bit weights extend its original dispatcher. Granularity, BMM-input quantization, special tokens and alpha are configured.
- [OmniQuant feffe8e](https://github.com/OpenGVLab/OmniQuant/tree/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14): learned equivalent transformations and weight clipping, with explicit GQA, biased-projection and Transformers RoPE compatibility changes. Native persistence is externalized to the pipeline.
- [SpinQuant 8f47aa3](https://github.com/facebookresearch/SpinQuant/tree/8f47aa3f00e8662caf1a484153920a07e5281c3a): SGDG rotation learning and final RTN. Qwen uses an explicit decoder-layout adapter, V-bias rotations and exact order-76 Hadamard support for its 4864-wide MLP. These are our adaptations.

The CPU SpinQuant implementation uses a Torch Hadamard reference, constant learning
rate, no autocast and no gradient clipping. CPU OmniQuant disables CUDA AMP/scaling.
Do not describe those implementations as the original distributed GPU launcher.
The CUDA OmniQuant configs disable AMP during optimization: the pinned
[upstream launcher](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/main.py#L235)
automatically does this when either weights or activations use 8 bits. Calling
the inner quantizer bypasses that launcher policy, so our YAML must provide it
explicitly. This optimization precision does not change the W8A8/W4A8 bit settings
or FP16 model-loading policy. CUDA
SpinQuant exposes cosine/constant scheduling, warmup steps, clipping and optional
BF16 autocast, using the compiled Hadamard operator. These policies are recorded
in the recipe; our single-GPU loop is not the upstream distributed Trainer/FSDP
launcher. Their actual GPU behavior still requires node validation.

SmoothQuant's reference configuration adopts upstream 512-row/512-token, seed-42
calibration and alpha 0.5 where the paper omits those values. WikiText2 train and
blank filtering are explicit choices. Smoke presets reduce these limits. The
original SmolLM family is an explicit source choice because the paper also refers
to SmolLM2 elsewhere. Checkpoint/data revisions and tokenizer choices are recorded.

The notebook is not an authority for artifact restoration: its OmniQuant path
used SmoothQuant wrappers after loading an HF checkpoint. This project restores
each method's own native operators and state. The inspected upstream OmniQuant
packed path is weight-only (2/3/4-bit weights, at least 16-bit activations), while
SpinQuant's ExecuTorch export is a different deployment protocol. Neither is
silently substituted for the selected W8A8/W4A8 accuracy backend.

## Experiment measurements

Accuracy is conditional answer-choice likelihood. Config controls prompt fields,
choice preprocessing, special tokens, context truncation, score normalization and
tie handling. Both raw sum and per-character normalization are reported by the
reference config because the paper does not identify which accuracy variant its
tables use. Per-token normalization is also available. Task-specific field maps
and prompt options live in the dataset's experiment configuration.

PPL uses saved negative-log-likelihood sums and target counts. The default is
`exp(sum(NLL) / sum(targets))`; log base and aggregation are configured. The paper
does not specify every token-window, stride or remainder policy. Tokenization of
a complete corpus does not mean the whole corpus is sent to the model at once.

Inference measures fixed-input forwards. The reference shape is batch 1, sequence
128, with 10 warmups and 100 measured iterations. Smoke presets use shorter inputs
and fewer calls. This is input-token forward throughput, not autoregressive
output-token generation throughput. Both mean per-iteration TPS and total
tokens/total elapsed time are saved; YAML selects the reported aggregation.

Model storage is actual configured checkpoint-file bytes; original parameter
count is a separate field. MACs come from the profiler. Lower bit widths do not
cause an invented MAC reduction. The paper's Calflops "model size" is ambiguous,
so storage bytes and parameter count are not silently interchanged.

Quantization cost includes tokenization, calibration, optimization and conversion.
Fresh full-model loading, native serialization and later restore are outside the
backend timer. Observation covers the outer invocation, including save, and has
a separate interval. Backend GPU peaks, when available, include resident baseline
weights plus allocations during conversion. All current backends measure in the
process doing the work; a launcher cannot supply a child worker's CUDA peak.

CUDA work is synchronized at configured boundaries and its allocator peak is
reset/read explicitly. CPU fields cannot supply that counter. Periodic RSS is
sampled process memory, not a within-call peak. The optional CPU composite uses
maximum call-end RSS across measured forwards or cost repetitions and labels that
proxy explicitly. Environment/observer settings must stay comparable across runs.

## Composite interpretations

Inputs must have matching model, variant, task/split and protocol identities.
Counts, complete cohorts, repetition settings and comparison shapes are checked.
Each configured task contributes one ratio rather than being weighted by its
number of questions. The example scale is 100; improvements are not capped.

- **SLMQ_perf:** accuracy is `variant / FP16`. Optional PPL uses `FP16 / variant`
  because lower PPL is better; direct-ratio interpretation is also configurable.
  The default score is RMS across task ratios. Arithmetic mean is available.
- **SLMQ_infer:** memory and model size use `FP16 / variant`; measured throughput
  uses `variant / FP16`. Inverse MACs are a separately labelled efficiency choice.
  Cohort aggregation and per-model versus pooled reporting are configurable.
- **SLMQ_quant:** time/memory use the selected cohort maximum divided by the
  method's measured value. Per-model/dataset versus global references and the
  order of cohort/metric aggregation are explicit. Changing the method cohort
  changes normalized scores; use a separate fixed-width cohort for comparisons.

Equation 1's expectation/summation wording and its treatment of WikiText2 are
ambiguous. Including inverse PPL as an extra RMS component reproduces some table
entries to rounding; this is an inference, not verified author code. Likewise,
inverse MAC ratios reproduce some Table 3 values, despite throughput wording.
Equation 3's prose mixes per-model/dataset and global normalization descriptions.
The implementation exposes these choices rather than adjusting results to force
a match. Published rounded values do not reconstruct every printed score exactly.

Zero FP16 accuracy makes a retention ratio undefined. The default policy raises.
`record_null` writes an explicit undefined status and blank score, preserving the
affected task rather than dropping it or fabricating a number. Full configured
suite and mathematically defined score are separate concepts.
