#!/usr/bin/env bash
set -euo pipefail
python -m unittest discover -s scripts -p 'check_observation.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
