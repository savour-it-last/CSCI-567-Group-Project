#!/usr/bin/env bash
set -euo pipefail

# --real uses the SAME YAML and existing checkpoint, on the Mac or node.
if [[ "${1:-}" == "--real" ]]; then
  shift
  python -m scripts.check_model_loading_real "$@"
  exit
fi
if [[ "$#" -ne 0 ]]; then
  echo "Usage: bash scripts/smoke_model_loading.sh [--real --config PATH]" >&2
  exit 2
fi

# Default checks use SDK mocks: no model download, Torch import, or inference.
python -m unittest discover -s scripts -p 'check_model_loading.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
