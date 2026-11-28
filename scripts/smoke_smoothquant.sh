#!/usr/bin/env bash
set -euo pipefail
# Fast checks need no model SDK. Run the actual method in the shared GPU image:
# python -m scripts.check_smoothquant_real --tiny
# python -m scripts.check_smoothquant_real --config /path/to/your/config.yaml
python -m unittest scripts.check_smoothquant -v
bash scripts/check.sh
