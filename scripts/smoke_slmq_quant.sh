#!/usr/bin/env bash
set -euo pipefail

# Saved mock costs -> production cost summary CSV -> composite; no GPU/model work.
python -m unittest discover -s scripts -p 'check_slmq_quant.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
