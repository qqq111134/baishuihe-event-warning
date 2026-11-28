#!/usr/bin/env bash
set -euo pipefail
export DATA="${DATA:-data/processed_features.csv}"
export OUT="${OUT:-outputs}"
mkdir -p "$OUT"

python src/full_benchmark.py
python src/threshold_sensitivity.py
python src/point_vs_event.py
python src/recompute_metrics.py
python src/per_zone.py
