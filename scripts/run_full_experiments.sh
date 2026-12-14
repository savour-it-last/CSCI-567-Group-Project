#!/usr/bin/env bash
set -euo pipefail

# Reuse an already-built, source-compatible image. This script never builds one.
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
models_root="${1:?Usage: bash scripts/run_full_experiments.sh /absolute/five_model_quantization [runner options]}"
shift
[[ "$models_root" = /* ]] || { echo 'Saved-model folder must be absolute.' >&2; exit 1; }
[[ -f "$models_root/model_revisions.json" ]] || { echo 'Missing model_revisions.json; check the saved-model folder.' >&2; exit 1; }
models_root="$(cd -- "$models_root" && pwd)"
image_name="${FULL_EXPERIMENT_IMAGE:-csci567-quantization:qwen-omni-fp32-buffers}"
container_name="${FULL_EXPERIMENT_CONTAINER:-five-model-full-experiments}"
plan=false
for argument in "$@"; do
  if [[ "$argument" = --plan ]]; then plan=true; fi
done
docker_args=(run --rm --ipc=host --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e HF_HOME=/data/hf_cache -e TOKENIZERS_PARALLELISM=false
  -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
  --mount "type=bind,source=$models_root,target=/data"
  --mount "type=bind,source=$repo_root/src/pipeline_runner.py,target=/app/src/pipeline_runner.py,readonly"
  --mount "type=bind,source=$repo_root/src/model_runners/stable_attention.py,target=/app/src/model_runners/stable_attention.py,readonly"
  --mount "type=bind,source=$repo_root/src/datasets/subset.py,target=/app/src/datasets/subset.py,readonly"
  --mount "type=bind,source=$repo_root/src/pipelines/dataset_subset.py,target=/app/src/pipelines/dataset_subset.py,readonly"
  --mount "type=bind,source=$repo_root/src/models/config.py,target=/app/src/models/config.py,readonly"
  --mount "type=bind,source=$repo_root/src/experiments/multiple_choice.py,target=/app/src/experiments/multiple_choice.py,readonly"
  --mount "type=bind,source=$repo_root/configs/acquisition.yaml,target=/app/configs/acquisition.yaml,readonly"
  --mount "type=bind,source=$repo_root/scripts/run_full_experiments.py,target=/app/scripts/run_full_experiments.py,readonly"
  --mount "type=bind,source=$repo_root/scripts/quantize_five_models.py,target=/app/scripts/quantize_five_models.py,readonly")
if [[ "$plan" = false ]]; then
  docker_args+=(-d --gpus all --name "$container_name")
fi
docker "${docker_args[@]}" --entrypoint python "$image_name" \
  -m scripts.run_full_experiments --models-root /data "$@"
if [[ "$plan" = false ]]; then
  echo "Started $container_name; follow with: docker logs -f $container_name"
  echo "Results: $models_root/full_experiments (unless --output-root overrides it)"
fi
