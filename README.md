# Baishuihe event-level landslide early warning

Research code for the manuscript:

> **Event-level early warning of reservoir landslides under zero-inflated monitoring data: a rolling-origin comparison of statistical, machine-learning and deep-learning models**

The repository compares nine models for event-level warning at the Baishuihe landslide (Three Gorges Reservoir, China). An event sample is a three-month cumulative displacement of at least 38 mm; models are trained on the past and tested on 2010, 2011 and 2012 in a rolling-origin design.

## What is here

```
src/
  full_benchmark.py        # nine models, three folds, R90 threshold, event metrics
  threshold_sensitivity.py # RF at 10/22/38/55/80 mm
  point_vs_event.py        # point R²/MAE versus event skill
  recompute_metrics.py     # unified lead-time/event metrics
  per_zone.py              # within-zone skill
  make_synthetic_data.py   # small synthetic table for a smoke test
data/
  sample_features.csv      # synthetic, schema-compatible; not the real record
docs/
  REPRODUCING.md
  ZENODO_RELEASE.md
```

## Quick start (smoke test)

Use Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/make_synthetic_data.py

# Windows PowerShell
$env:DATA="data/sample_features.csv"
$env:OUT="outputs"

# macOS/Linux
# export DATA=data/sample_features.csv
# export OUT=outputs

python src/full_benchmark.py
python src/threshold_sensitivity.py
python src/point_vs_event.py
python src/recompute_metrics.py
python src/per_zone.py
```

The synthetic sample is only for checking that the pipeline runs; it does **not** reproduce the numbers in the paper.

## Reproducing the paper

The processed feature table is not included because the raw GPS, rainfall and water-level records are managed by the National Field Scientific Observation and Research Station for Landslides in the Three Gorges Reservoir Area. Request `processed_features.csv` from the corresponding author under a data-use agreement, place it at `data/processed_features.csv`, then run with:

```bash
DATA=data/processed_features.csv OUT=outputs python src/full_benchmark.py
DATA=data/processed_features.csv OUT=outputs python src/threshold_sensitivity.py
DATA=data/processed_features.csv OUT=outputs python src/point_vs_event.py
OUT=outputs python src/recompute_metrics.py
OUT=outputs python src/per_zone.py
```

`full_benchmark.py` takes roughly 1.5 minutes on the 213-row synthetic sample and longer on the full 781-row table because the GRU is trained with three seeds and three folds on CPU.

## Input schema

`processed_features.csv` must contain:

| Column | Meaning |
|---|---|
| `month` | `YYYY-MM-01` |
| `node` | GPS node id (ZG91–ZG94, ZG118–ZG120, DX-01–DX-04) |
| `zone` | `强变形带`, `过渡带`, `稳定带` |
| `node_id` | integer node code |
| `elevation_m` | node elevation |
| `rain_mm` | monthly rainfall |
| `rain_lag1_mm` | one-month lagged rainfall |
| `rain_lag3_sum_mm` | three-month rainfall sum |
| `api` | antecedent precipitation index |
| `water_level_mean_m` | monthly mean reservoir level |
| `water_level_drop_m` | month-to-month level change |
| `dy_mm` | monthly displacement |
| `cum_disp_mm` | cumulative displacement |
| `disp_acc_mm` | displacement increment/acceleration proxy |
| `disp_ma3_mm` | three-month moving average of `dy_mm` |

The sample file has the same columns.

## Outputs

| File | Content |
|---|---|
| `outputs/results_event.csv` | fold × model metrics at max-F1 and R90 |
| `outputs/summary_event.csv` | mean/std across folds |
| `outputs/test_predictions.csv` | per-sample test predictions |
| `outputs/threshold_sensitivity.csv` | RF at five thresholds |
| `outputs/point_vs_event_regression.csv` | point R²/MAE by fold |
| `outputs/results_event_corrected.csv` | unified lead-time/event metrics |

## Notes

- Code is research-grade, not a Python package. Scripts are executed in the order above.
- Comments and some printed output are in Chinese; column names and outputs are in English.
- Seeds: 42 for the main models, 42/7/2024 for the GRU. `torch` runs on CPU by default.
- The synthetic sample may produce different event counts and scores from the paper.

## Citation

If you use this code, cite the manuscript and the repository release (see `CITATION.cff`). Replace the placeholder GitHub URL in `CITATION.cff` after creating the repository.

## License

MIT. See `LICENSE`.
