#!/usr/bin/env bash
set -euo pipefail
ruff format --check .
ruff check .
mypy --strict base.py src scripts/check_acquisition.py
