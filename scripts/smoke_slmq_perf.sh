#!/usr/bin/env bash
set -euo pipefail

# Exercise the real calculator and accuracy -> saved CSV -> composite CLI flow.
python -m unittest discover -s scripts -p 'check_slmq_perf.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
