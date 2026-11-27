#!/usr/bin/env bash
set -euo pipefail
# Dispatch/persistence regressions use a synthetic backend; real method check:
# python -m scripts.check_smoothquant_real --config /path/to/config.yaml
python -m unittest discover -s scripts -p 'check_quantization_experiment.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
