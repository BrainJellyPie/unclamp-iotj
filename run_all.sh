#!/usr/bin/env bash
# Prepares the region arrays and runs every experiment and analysis in sequence.
# Each experiment can also be split over several processes:
#   python run_all_btm_experiments.py <experiment> <worker_id> <n_workers>
set -euo pipefail
cd "$(dirname "$0")"
python prep_data.py
for E in main examples ablation supervised region_size history battery_size controller resolution; do
  python run_all_btm_experiments.py "$E"
done
for A in phases corrected quantiles updates starts conditions; do
  python analyses.py "$A"
done
