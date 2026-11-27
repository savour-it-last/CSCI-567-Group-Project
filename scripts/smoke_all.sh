#!/usr/bin/env bash
set -euo pipefail

# CPU-only fixtures exercise every calculator, CLI handoff, and setup/acquisition test.
python -m unittest discover -s scripts -p 'check_*.py' -v
bash scripts/check.sh
bash -n setup.sh scripts/*.sh
