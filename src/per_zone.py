# -*- coding: utf-8 -*-
"""per_zone_analysis.py —— 事件预警的分区技能分析"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = os.environ.get('OUT', 'outputs')
P = pd.read_csv(os.path.join(OUT, 'test_predictions.csv'), encoding='utf-8-sig')
P['event'] = (P['y_cum'] >= 38).astype(int)

print('models:', sorted(P['model'].unique()))
print('folds:', sorted(P['fold'].unique()))

rows = []
for (fold, model), g in P.groupby(['fold', 'model']):
    if g['event'].nunique() < 2:
        continue
    row = dict(fold=fold, model=model, n=len(g), pos=int(g['event'].sum()),
               auc=roc_auc_score(g['event'], g['prob']),
               ap=average_precision_score(g['event'], g['prob']))
    rows.append(row)
R = pd.DataFrame(rows)
print('\n=== overall ===')
print(R.round(3).to_string(index=False))
print('\n=== mean by model ===')
print(R.groupby('model')[['auc', 'ap']].mean().round(3).to_string())

print('\n=== within strong zone ===')
rows = []
for (fold, model), g in P[P.zone == '强变形带'].groupby(['fold', 'model']):
    if g['event'].nunique() < 2 or len(g) < 10:
        continue
    rows.append(dict(fold=fold, model=model, n=len(g), pos=int(g['event'].sum()),
                     auc=roc_auc_score(g['event'], g['prob']),
                     ap=average_precision_score(g['event'], g['prob'])))
S = pd.DataFrame(rows)
print(S.round(3).to_string(index=False))
print('\nmean by model (strong zone):')
print(S.groupby('model')[['auc', 'ap']].mean().round(3).to_string())
