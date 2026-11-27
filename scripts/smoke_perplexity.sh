#!/usr/bin/env bash
set -euo pipefail

# Exercise the production benchmark and CLI using saved mock losses, without an LLM.
python -m unittest discover -s scripts -p 'check_perplexity.py' -v
ruff check --no-cache src scripts
ruff format --check --no-cache src scripts
mypy --strict base.py src scripts
