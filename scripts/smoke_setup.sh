#!/usr/bin/env bash
set -euo pipefail

# Safe local checks: fixture commands replace Docker; nothing gets installed.
bash -n setup.sh
python -m unittest discover -s scripts -p 'check_setup.py' -v
