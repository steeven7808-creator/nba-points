#!/usr/bin/env bash
# Reproduce every table and chart in results/.
set -euo pipefail
cd "$(dirname "$0")"
python fetch_data.py
python -m pytest -q
python ablation.py
python evaluate.py
python evaluate.py --test
python plot_results.py
