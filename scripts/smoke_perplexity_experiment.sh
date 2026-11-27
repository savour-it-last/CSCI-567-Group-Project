#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--tiny" ]]; then
  shift
  python -m scripts.check_perplexity_experiment_real --tiny "$@"
  exit
fi
if [[ "${1:-}" == "--real" ]]; then
  shift
  python -m scripts.check_perplexity_experiment_real "$@"
  exit
fi
if [[ "$#" -ne 0 ]]; then
  echo "Usage: bash scripts/smoke_perplexity_experiment.sh [--tiny | --real --config PATH]" >&2
  exit 2
fi
python -m unittest discover -s scripts -p 'check_perplexity_experiment.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
