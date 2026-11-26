#!/usr/bin/env bash
set -euo pipefail

# Mock saved outputs go through the production calculator and real CLI.
# Nothing is downloaded and no model is loaded.
python -m unittest discover -s scripts -p 'check_accuracy.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
