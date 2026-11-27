#!/usr/bin/env bash
set -euo pipefail

# Saved observer-output fixtures exercise the production benchmark; no GPU/LLM.
python -m unittest discover -s scripts -p 'check_quantization_cost.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
