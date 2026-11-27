#!/usr/bin/env bash
set -euo pipefail

# Production inference -> saved CSV -> composite, using local synthetic data only.
python -m unittest discover -s scripts -p 'check_slmq_infer.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
