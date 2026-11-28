# -*- coding: utf-8 -*-
"""point_vs_event.py —— 点预测（R²/MAE）与事件预警（AUC/命中率）的对照"""
import os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')
OUT = os.environ.get('OUT', 'outputs')
os.makedirs(OUT, exist_ok=True)
DATA = os.environ.get('DATA', 'data/processed_features.csv')
W, H = 12, 3

df = pd.read_csv(DATA, encoding='utf-8-sig'); df['month'] = pd.to_datetime(df['month'])
df = df.sort_values(['node', 'month']).reset_index(drop=True)
zone_map = {'强变形带': 0, '过渡带': 1, '稳定带': 2}; df['zc'] = df['zone'].map(zone_map)
DYN = ['rain_mm','rain_lag1_mm','rain_lag3_sum_mm','api','water_level_mean_m',
       'water_level_drop_m','dy_mm','cum_disp_mm','disp_acc_mm','disp_ma3_mm']
Xt, yc, meta = [], [], []
for node, g in df.groupby('node'):
    g = g.sort_values('month').reset_index(drop=True); dy = g['dy_mm'].values
    for i in range(len(g) - W - H + 1):
        fut = dy[i+W:i+W+H]; cum = float(fut.sum()); tgt = g['month'].iloc[i+W]
        Xt.append([dy[max(0,i+W-3):i+W].sum(), g['cum_disp_mm'].iloc[i+W-1],
                   g['rain_mm'].values[i+W-3:i+W].sum(), g['rain_mm'].values[i:i+W].sum(),
                   g['api'].iloc[i+W-1], g['water_level_mean_m'].iloc[i+W-1],
                   g['water_level_drop_m'].iloc[i+W-1], np.mean(dy[i:i+W]), np.max(dy[i:i+W]),
                   g['elevation_m'].iloc[0], g['zc'].iloc[0],
                   np.sin(2*np.pi*tgt.month/12), np.cos(2*np.pi*tgt.month/12)])
        yc.append(cum); meta.append((node, g['zone'].iloc[0], tgt, tgt.year))
Xt = np.array(Xt, dtype=np.float32); yc = np.array(yc); meta = pd.DataFrame(meta, columns=['node','zone','month','year'])

FOLDS = [('T2010','2009-06-30','2009-12-31',2010), ('T2011','2010-06-30','2010-12-31',2011),
         ('T2012','2011-06-30','2011-12-31',2012)]

rows = []
for name, a, b, year in FOLDS:
    tr = (meta['month'] <= a).values
    va = ((meta['month'] > a) & (meta['month'] <= b)).values
    te = ((meta['month'] > b) & (meta['year'] == year)).values
    rf = RandomForestRegressor(n_estimators=500, max_depth=6, min_samples_leaf=3,
                               random_state=42, n_jobs=1)
    rf.fit(Xt[tr], yc[tr])
    pred = rf.predict(Xt[te])
    true = yc[te]
    persist = Xt[te, 0]
    for model, p in [('RF-Reg', pred), ('Persistence', persist)]:
        rows.append(dict(fold=name, model=model,
                         mae=mean_absolute_error(true, p),
                         rmse=np.sqrt(mean_squared_error(true, p)),
                         r2=r2_score(true, p),
                         true_mean=float(true.mean()), true_max=float(true.max())))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, 'point_vs_event_regression.csv'), index=False, encoding='utf-8-sig')
print(R.round(3).to_string(index=False))
print('\nmean:')
print(R.groupby('model')[['mae','rmse','r2']].mean().round(3).to_string())
