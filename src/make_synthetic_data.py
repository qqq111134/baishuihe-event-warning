# -*- coding: utf-8 -*-
"""Generate a small synthetic dataset with the same schema as the processed
Baishuihe feature table. For smoke tests only; it does not reproduce the paper."""
import os
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_features.csv')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
rng = np.random.default_rng(42)

months = pd.date_range('2007-01-01', '2012-11-01', freq='MS')
rows = []
for node, zone, amp in [('ZG93', '强变形带', 150), ('ZG94', '过渡带', 55), ('ZG91', '稳定带', 3)]:
    rain = np.where(np.isin(months.month, [5, 6, 7, 8, 9, 10]),
                    rng.uniform(80, 260, len(months)), rng.uniform(0, 30, len(months)))
    water = 155 + 8 * np.sin(2 * np.pi * (months.month - 2) / 12) + rng.normal(0, 0.6, len(months))
    dy = np.where(np.isin(months.month, [5, 6, 7, 8, 9, 10]),
                  rng.gamma(2.0, amp / 4.0, len(months)), 0.0)
    dy = np.round(np.maximum(dy, 0), 1)
    cum = np.cumsum(dy)
    api = pd.Series(rain).rolling(3, min_periods=1).sum().values * 0.7
    for i, m in enumerate(months):
        rows.append(dict(
            month=m.strftime('%Y-%m-%d'), node=node, zone=zone, node_id=abs(hash(node)) % 1000,
            elevation_m=180 + 20 * (node == 'ZG94') + 10 * (node == 'ZG91'),
            rain_mm=round(float(rain[i]), 1),
            rain_lag1_mm=round(float(rain[i - 1]), 1) if i else 0.0,
            rain_lag3_sum_mm=round(float(rain[max(0, i - 2):i + 1].sum()), 1),
            api=round(float(api[i]), 1),
            water_level_mean_m=round(float(water[i]), 2),
            water_level_drop_m=round(float(water[i] - water[i - 1]), 2) if i else 0.0,
            dy_mm=float(dy[i]),
            cum_disp_mm=round(float(cum[i]), 1),
            disp_acc_mm=round(float(dy[i] - dy[i - 1]), 1) if i else 0.0,
            disp_ma3_mm=round(float(dy[max(0, i - 2):i + 1].mean()), 1),
        ))

pd.DataFrame(rows).to_csv(OUT, index=False, encoding='utf-8-sig')
print('saved', OUT, len(rows), 'rows')
