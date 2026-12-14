#!/usr/bin/env bash
set -euo pipefail

# Host wrapper only; every model/calculator runs inside the single pinned image.
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${1:?Usage: bash scripts/smoke_cuda.sh /absolute/output_folder [config.yaml]}"
config_file="${2:-$repo_root/configs/all_quantizers_cuda_smoke.yaml}"
image_name="${CUDA_SMOKE_IMAGE:-csci567-quantization:cuda-smoke}"
entry_module=scripts.check_cuda_pipeline_real
entry_args=(--config /smoke/config.yaml)
if [[ "${CUDA_SMOKE_DEBUG:-0}" = 1 || "${CUDA_SMOKE_DEBUG:-0}" = mini ]]; then
  entry_module=scripts.debug_cuda
fi
if [[ "${CUDA_SMOKE_DEBUG:-0}" = mini ]]; then
  entry_args+=(--quantization-only)
fi
[[ "$output_dir" = /* ]] || { echo 'Output folder must be absolute.' >&2; exit 1; }
[[ "$(uname -s)" = Linux ]] || { echo 'CUDA smoke requires a Linux NVIDIA host.' >&2; exit 1; }
command -v docker >/dev/null || { echo 'Docker is missing; run setup.sh on the node.' >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'The host NVIDIA driver is missing or inaccessible.' >&2; exit 1; }
docker info >/dev/null
nvidia-smi
[[ ! -e "$output_dir/run" ]] || { echo 'Choose a fresh output folder; run/ already exists.' >&2; exit 1; }
mkdir -p -- "$output_dir"
config_file="$(cd -- "$(dirname -- "$config_file")" && pwd)/$(basename -- "$config_file")"
source_commit="$(git -C "$repo_root" rev-parse HEAD)"
docker build --target quantization --build-arg "SOURCE_COMMIT=$source_commit" -t "$image_name" "$repo_root" 2>&1 | tee "$output_dir/docker_build.log" "$output_dir/tests.log"
# Docker also needs the host NVIDIA Container Toolkit configured for --gpus.
# /data/run must be fresh; all intermediate checkpoints/results remain mounted.
docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/data/hf_cache -e TOKENIZERS_PARALLELISM=false \
  --mount "type=bind,source=$output_dir,target=/data" \
  --mount "type=bind,source=$config_file,target=/smoke/config.yaml,readonly" \
  --entrypoint python "$image_name" \
  -m "$entry_module" "${entry_args[@]}" \
  2>&1 | tee -a "$output_dir/cuda_smoke.log" "$output_dir/tests.log"
