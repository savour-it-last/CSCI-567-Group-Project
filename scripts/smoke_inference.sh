#!/usr/bin/env bash
set -euo pipefail

# Saved mock calls exercise the production calculator and CLI without an LLM/GPU.
python -m unittest discover -s scripts -p 'check_inference.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
