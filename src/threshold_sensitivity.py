# -*- coding: utf-8 -*-
"""threshold_sensitivity.py —— 事件阈值敏感性（RF，3折，R90 工作点）"""
import os, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

warnings.filterwarnings('ignore')
OUT = os.environ.get('OUT', 'outputs')
os.makedirs(OUT, exist_ok=True)
DATA = os.environ.get('DATA', 'data/processed_features.csv')
W, H = 12, 3
THRS = [10, 22, 38, 55, 80]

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

def seq_events(flags):
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None: start = i
        elif not f and start is not None: out.append((start, i-1)); start = None
    if start is not None: out.append((start, len(flags)-1))
    return out

def ev_metrics(d, prob, thr_alarm, event_thr):
    hits = miss = fa = early = late = 0; leads = []
    for node, g in d.assign(prob=prob).groupby('node'):
        g = g.sort_values('month')
        tev = seq_events((g['y_cum'].values >= event_thr))
        pev = seq_events((g['prob'].values >= thr_alarm))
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
    return dict(hit=hits/n if n else np.nan, early=early/n if n else np.nan,
                late=late, fa=fa, lead=float(np.mean(leads)) if leads else np.nan)

def pick_r90(y, p):
    cands = np.unique(np.quantile(p, np.linspace(0.3, 0.99, 80)))
    t90 = cands[0]
    for t in cands:
        pred = (p >= t).astype(int)
        if y.sum() and pred[y == 1].mean() >= 0.9: t90 = t
    return t90

rows = []
for thr in THRS:
    y = (yc >= thr).astype(int)
    for name, a, b, year in FOLDS:
        tr = (meta['month'] <= a).values
        va = ((meta['month'] > a) & (meta['month'] <= b)).values
        te = ((meta['month'] > b) & (meta['year'] == year)).values
        if y[te].sum() == 0 or y[tr].sum() == 0:
            continue
        rf = RandomForestClassifier(n_estimators=500, max_depth=5, min_samples_leaf=3,
                                    class_weight='balanced_subsample', random_state=42, n_jobs=1)
        rf.fit(Xt[tr], y[tr])
        pva, pte = rf.predict_proba(Xt[va])[:,1], rf.predict_proba(Xt[te])[:,1]
        t = pick_r90(y[va], pva)
        dte = meta[te].reset_index(drop=True); dte['y_cum'] = yc[te]
        em = ev_metrics(dte, pte, t, thr)
        rows.append(dict(event_thr=thr, fold=name, n_events=int(y[te].sum()),
                         auc=roc_auc_score(y[te], pte) if len(np.unique(y[te]))>1 else np.nan,
                         ap=average_precision_score(y[te], pte) if y[te].sum() else np.nan,
                         f1=f1_score(y[te], (pte>=t).astype(int), zero_division=0),
                         **em))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, 'threshold_sensitivity.csv'), index=False, encoding='utf-8-sig')
print(R.round(3).to_string(index=False))
print('\nmean by event_thr:')
print(R.groupby('event_thr')[['auc','ap','f1','hit','early','fa']].mean().round(3).to_string())
