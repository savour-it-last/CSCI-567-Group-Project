#!/usr/bin/env bash
set -euo pipefail
# Interface/regression check only: the CLI has no registered paper quantizer yet.
python -m unittest discover -s scripts -p 'check_quantization_experiment.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
