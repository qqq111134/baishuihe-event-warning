$ErrorActionPreference = "Stop"
$env:DATA = if ($env:DATA) { $env:DATA } else { "data/processed_features.csv" }
$env:OUT = if ($env:OUT) { $env:OUT } else { "outputs" }
New-Item -ItemType Directory -Force -Path $env:OUT | Out-Null

python src/full_benchmark.py
python src/threshold_sensitivity.py
python src/point_vs_event.py
python src/recompute_metrics.py
python src/per_zone.py
