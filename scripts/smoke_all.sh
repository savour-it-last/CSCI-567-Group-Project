#!/usr/bin/env bash
set -euo pipefail

# One entry for the complete suite or an individual check module.
[[ "$#" -le 1 ]] || { echo 'Usage: bash scripts/smoke_all.sh [module]' >&2; exit 2; }
pattern='check_*.py'
if [[ "$#" -eq 1 ]]; then
  [[ "$1" =~ ^[a-z][a-z0-9_]*$ && -f "scripts/check_$1.py" ]] || {
    echo "Unknown check module: $1" >&2; exit 2;
  }
  pattern="check_$1.py"
fi
python -m unittest discover -s scripts -p "$pattern" -v
bash scripts/check.sh
bash -n setup.sh scripts/*.sh
