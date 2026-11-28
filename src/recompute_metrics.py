# -*- coding: utf-8 -*-
"""recompute_event_metrics.py —— 用统一的提前量定义重算事件指标

定义：
- 事件：连续月份 y_cum>=38 的区间 [ts, te]。
- 报警：连续月份 prob>=thr 的区间 [ps, pe]。
- 匹配：ps <= te 且 pe >= ts - H。
- 提前量：若 ps <= ts，lead = ts - ps + 1（报警在事件起始月之前发出，至少 1 个月）；
          若 ps > ts（事件已开始后才报警），lead = 0，记为 late detection。
"""
import os
import numpy as np, pandas as pd

OUT = os.environ.get('OUT', 'outputs')
os.makedirs(OUT, exist_ok=True)
P = pd.read_csv(f'{OUT}/test_predictions.csv', encoding='utf-8-sig')
R = pd.read_csv(f'{OUT}/results_event.csv', encoding='utf-8-sig')
H, EV = 3, 38.0

def seq_events(flags):
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None: start = i
        elif not f and start is not None: out.append((start, i-1)); start = None
    if start is not None: out.append((start, len(flags)-1))
    return out

def ev_metrics(d, thr):
    hits = miss = fa = early = late = 0
    leads = []
    for node, g in d.groupby('node'):
        g = g.sort_values('month')
        tev = seq_events((g['y_cum'].values >= EV))
        pev = seq_events((g['prob'].values >= thr))
        matched = set()
        for ts, te in tev:
            ok = False
            for k, (ps, pe) in enumerate(pev):
                if k in matched: continue
                if ps <= te and pe >= ts - H:
                    matched.add(k); hits += 1
                    if ps <= ts:
                        early += 1; leads.append(ts - ps + 1)
                    else:
                        late += 1
                    ok = True; break
            if not ok: miss += 1
        fa += len(pev) - len(matched)
    n = hits + miss
    return dict(hit_rate=hits/n if n else np.nan, early_hit_rate=early/n if n else np.nan,
                late_detections=late, false_alarms=fa,
                mean_lead=float(np.mean(leads)) if leads else np.nan,
                median_lead=float(np.median(leads)) if leads else np.nan)

rows = []
for _, r in R.iterrows():
    if r['seed'] != -1:
        continue
    fold, model, op, thr = r['fold'], r['model'], r['op'], r['thr']
    sub = P[(P.fold == fold) & (P.model == model)]
    if len(sub) == 0:
        continue
    m = ev_metrics(sub, thr)
    rows.append(dict(fold=fold, model=model, op=op, thr=thr,
                     auc=r['auc'], ap=r['ap'], f1=r['f1'], prec=r['prec'], rec=r['rec'], **m))

C = pd.DataFrame(rows)
C.to_csv(f'{OUT}/results_event_corrected.csv', index=False, encoding='utf-8-sig')
print(C.round(3).to_string(index=False))
print('\n=== mean by model × op ===')
print(C.groupby(['model','op'])[['auc','ap','f1','hit_rate','early_hit_rate','false_alarms','mean_lead','median_lead']].mean().round(3).to_string())
