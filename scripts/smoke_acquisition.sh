#!/usr/bin/env bash
set -euo pipefail

# CPU only. No real model downloads or GPU allocation.
# Requires requirements-dev.txt in the active environment.
python -m unittest discover -s scripts -p 'check_acquisition.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts/check_acquisition.py
