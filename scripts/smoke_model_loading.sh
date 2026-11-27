#!/usr/bin/env bash
set -euo pipefail

# Default checks use SDK mocks: no model download, Torch import, or inference.
python -m unittest discover -s scripts -p 'check_model_loading.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
