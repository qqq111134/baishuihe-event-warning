# Data

## Included

`sample_features.csv` is a **synthetic** table with the same schema as the processed Baishuihe feature table. It has 3 nodes × 71 months and is only for smoke-testing the code. It does not reproduce the paper's numbers.

## Not included

The real processed feature table (`processed_features.csv`, 781 rows × 15 columns) is not included. The raw GPS, rainfall and water-level records are managed by the National Field Scientific Observation and Research Station for Landslides in the Three Gorges Reservoir Area. Request the processed table from the corresponding author under a data-use agreement.

## Schema

| Column | Meaning |
|---|---|
| `month` | `YYYY-MM-01` |
| `node` | GPS node id |
| `zone` | `强变形带`, `过渡带`, `稳定带` |
| `node_id` | integer node code |
| `elevation_m` | node elevation (m) |
| `rain_mm` | monthly rainfall (mm) |
| `rain_lag1_mm` | one-month lagged rainfall (mm) |
| `rain_lag3_sum_mm` | three-month rainfall sum (mm) |
| `api` | antecedent precipitation index |
| `water_level_mean_m` | monthly mean reservoir level (m) |
| `water_level_drop_m` | month-to-month level change (m) |
| `dy_mm` | monthly displacement (mm) |
| `cum_disp_mm` | cumulative displacement (mm) |
| `disp_acc_mm` | displacement increment/acceleration proxy |
| `disp_ma3_mm` | three-month moving average of `dy_mm` |

If you place the real table at `data/processed_features.csv`, it is ignored by `.gitignore` and will not be committed.
