# Reproducing the results

## 1. Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is recommended. `torch` runs on CPU; no GPU is required.

## 2. Data

- Smoke test: `python src/make_synthetic_data.py` creates `data/sample_features.csv`.
- Paper results: place the processed table at `data/processed_features.csv`.

## 3. Run order

```bash
# Windows PowerShell
$env:DATA="data/processed_features.csv"
$env:OUT="outputs"

# macOS/Linux
# export DATA=data/processed_features.csv
# export OUT=outputs

python src/full_benchmark.py
python src/threshold_sensitivity.py
python src/point_vs_event.py
python src/recompute_metrics.py
python src/per_zone.py
```

`full_benchmark.py` writes the main predictions and metrics; the later scripts read `outputs/test_predictions.csv` and `outputs/results_event.csv`.

## 4. What each output corresponds to

| Output | Manuscript item |
|---|---|
| `results_event.csv` | fold-wise model metrics (max-F1 and R90) |
| `summary_event.csv` | mean ± SD across folds (Tables 3–4) |
| `test_predictions.csv` | ROC/PR curves, trade-off, timeline |
| `threshold_sensitivity.csv` | Table 7, Figure 14 |
| `point_vs_event_regression.csv` | Table 2, Figure 8 |
| `results_event_corrected.csv` | corrected lead-time/event metrics |
| `per_zone.py` output | within-zone AUC/AP (Table 6) |

## 5. Notes

- `full_benchmark.py` trains the GRU with seeds 42, 7 and 2024 and averages the probabilities. On CPU, the full table takes substantially longer than the synthetic sample.
- The synthetic sample is for pipeline checks only; its class balance and event count differ from the paper.
- Some printed text and comments are in Chinese. Output column names are in English.
- If results differ slightly from the paper, check `scikit-learn`/`torch` versions and the random seeds.
