# -*- coding: utf-8 -*-
"""
real_event_experiments.py
=========================
白水河真实数据：事件级预警主实验（路线A）

设计：
- 样本：W=12 月窗口，H=3 月预测窗；事件 = 未来3个月累计位移 >= 38 mm。
- 滚动起源：T2010 / T2011 / T2012 三折；训练截止上一年6月，验证上一年下半年，测试当年全年。
- 模型：Persistence、Seasonal、SeasonRule、LR、RF、GBM、
        GRU-Clf（仅事件）、GRU-MT（事件+回归多任务）、
        GRU-Emb（多任务+节点/分区嵌入）、RF+GRU 集成。
- 阈值：验证集 max-F1 与 recall>=0.9 两个工作点。
- 指标：AUC、AP、F1、Precision、Recall、报警数、事件命中率、误报数、平均提前量。
- 输出：analysis/results_event.csv、analysis/summary_event.csv、analysis/zone_event.csv

用法：python real_event_experiments.py
"""
import os, json, warnings, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score)

warnings.filterwarnings('ignore')
DEV = torch.device('cpu')
SEED = 42

DATA = os.environ.get('DATA', 'data/processed_features.csv')
OUT = os.environ.get('OUT', 'outputs')
os.makedirs(OUT, exist_ok=True)

W, H = 12, 3
EVENT_THR = 38.0
SEEDS = [42, 7, 2024]

# ================= 1. 数据与样本 =================
df = pd.read_csv(DATA, encoding='utf-8-sig')
df['month'] = pd.to_datetime(df['month'])
df = df.sort_values(['node', 'month']).reset_index(drop=True)
zone_map = {'强变形带': 0, '过渡带': 1, '稳定带': 2}
df['zc'] = df['zone'].map(zone_map)

DYN = ['rain_mm', 'rain_lag1_mm', 'rain_lag3_sum_mm', 'api', 'water_level_mean_m',
       'water_level_drop_m', 'dy_mm', 'cum_disp_mm', 'disp_acc_mm', 'disp_ma3_mm']

Xw, Xt, y, yc, meta = [], [], [], [], []
for node, g in df.groupby('node'):
    g = g.sort_values('month').reset_index(drop=True)
    v = g[DYN].values
    dy = g['dy_mm'].values
    for i in range(len(g) - W - H + 1):
        fut = dy[i + W:i + W + H]
        cum = float(fut.sum())
        tgt = g['month'].iloc[i + W]
        win = np.concatenate([v[i:i + W],
                              np.tile([[g['elevation_m'].iloc[0], g['zc'].iloc[0]]], (W, 1))], axis=1)
        Xw.append(win.astype(np.float32))
        Xt.append([dy[max(0, i + W - 3):i + W].sum(), g['cum_disp_mm'].iloc[i + W - 1],
                   g['rain_mm'].values[i + W - 3:i + W].sum(), g['rain_mm'].values[i:i + W].sum(),
                   g['api'].iloc[i + W - 1], g['water_level_mean_m'].iloc[i + W - 1],
                   g['water_level_drop_m'].iloc[i + W - 1], np.mean(dy[i:i + W]), np.max(dy[i:i + W]),
                   g['elevation_m'].iloc[0], g['zc'].iloc[0],
                   np.sin(2 * np.pi * tgt.month / 12), np.cos(2 * np.pi * tgt.month / 12)])
        y.append(1 if cum >= EVENT_THR else 0)
        yc.append(cum)
        meta.append((node, g['zone'].iloc[0], g['zc'].iloc[0], tgt, cum, tgt.month, tgt.year))
Xw = np.array(Xw); Xt = np.array(Xt, dtype=np.float32)
y = np.array(y); yc = np.array(yc, dtype=np.float32)
meta = pd.DataFrame(meta, columns=['node', 'zone', 'zc', 'month', 'y_cum', 'cal', 'year'])
print(f'[data] samples={len(y)} pos={y.sum()} ({y.mean():.2%})')

# ================= 2. 折 =================
FOLDS = [
    dict(name='T2010', tr_end='2009-06-30', va_end='2009-12-31', year=2010),
    dict(name='T2011', tr_end='2010-06-30', va_end='2010-12-31', year=2011),
    dict(name='T2012', tr_end='2011-06-30', va_end='2011-12-31', year=2012),
]

def masks(f):
    m = meta['month']
    tr = (m <= f['tr_end']).values
    va = ((m > f['tr_end']) & (m <= f['va_end'])).values
    te = ((m > f['va_end']) & (meta['year'] == f['year'])).values
    return tr, va, te

# ================= 3. 事件指标 =================
def seq_events(flags):
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1)); start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out

def event_metrics(test_meta, prob, thr):
    """序列级：命中/漏报/误报/提前量 + 样本级指标"""
    hits = miss = fa = early = 0
    leads, alarm_months = [], 0
    for node, g in test_meta.assign(prob=prob).groupby('node'):
        g = g.sort_values('month')
        true_ev = seq_events((g['y_cum'].values >= EVENT_THR))
        pred_ev = seq_events((g['prob'].values >= thr))
        matched = set()
        alarm_months += sum(pe - ps + 1 for ps, pe in pred_ev)
        for ts, te in true_ev:
            ok = False
            for k, (ps, pe) in enumerate(pred_ev):
                if k in matched:
                    continue
                if ps <= te and pe >= ts - H:
                    matched.add(k); hits += 1
                    if ps <= ts - 1:
                        early += 1
                    leads.append(max(0, ts - ps)); ok = True; break
            if not ok:
                miss += 1
        fa += len(pred_ev) - len(matched)
    n_ev = hits + miss
    return dict(hit_rate=hits / n_ev if n_ev else np.nan, hits=hits, misses=miss,
                early_hits=early, early_hit_rate=early / n_ev if n_ev else np.nan,
                false_alarms=fa, alarm_months=alarm_months,
                mean_lead=float(np.mean(leads)) if leads else np.nan)

def op_thresholds(yv, pv):
    """验证集：max-F1 阈值；recall>=0.9 的最高阈值"""
    cands = np.unique(np.quantile(pv, np.linspace(0.30, 0.995, 100)))
    best_f1, t_f1 = -1, cands[0]
    for t in cands:
        p = (pv >= t).astype(int)
        f = f1_score(yv, p, zero_division=0)
        if f > best_f1:
            best_f1, t_f1 = f, t
    t_r90 = cands[0]
    for t in cands:
        p = (pv >= t).astype(int)
        if yv.sum() > 0 and p[yv == 1].mean() >= 0.9:
            t_r90 = t
    return float(t_f1), float(t_r90), float(best_f1)

def sample_metrics(yy, pp, thr):
    pred = (pp >= thr).astype(int)
    return dict(auc=roc_auc_score(yy, pp) if len(np.unique(yy)) > 1 else np.nan,
                ap=average_precision_score(yy, pp) if yy.sum() > 0 else np.nan,
                f1=f1_score(yy, pred, zero_division=0),
                prec=precision_score(yy, pred, zero_division=0),
                rec=recall_score(yy, pred, zero_division=0),
                n_alarms=int(pred.sum()), n_pos=int(yy.sum()), n=int(len(yy)))

# ================= 4. 基线 =================
def seasonal_scores(tr, d):
    clim = tr.groupby(['zone', 'cal'])['y_cum'].mean()
    return np.array([clim.get((r.zone, r.cal), tr['y_cum'].mean()) for r in d.itertuples()])

def season_rule(d):
    return ((d['cal'].values >= 5) & (d['cal'].values <= 10) & (d['zone'].values != '稳定带')).astype(float)

# ================= 5. GRU =================
class GRUEvent(nn.Module):
    def __init__(self, nf, hid=64, n_nodes=11, n_zones=3, use_emb=False, mt=False):
        super().__init__()
        self.use_emb, self.mt = use_emb, mt
        cin = nf
        if use_emb:
            self.node_emb = nn.Embedding(n_nodes, 8)
            self.zone_emb = nn.Embedding(n_zones, 4)
            cin = nf + 12
        self.gru = nn.GRU(cin, hid, num_layers=2, batch_first=True, dropout=0.2)
        self.att = nn.Linear(hid, 1)
        self.cls = nn.Sequential(nn.Dropout(0.2), nn.Linear(hid, 1))
        if mt:
            self.reg = nn.Sequential(nn.Dropout(0.2), nn.Linear(hid, 1))
    def forward(self, x, nid=None, zid=None):
        if self.use_emb:
            e = torch.cat([self.node_emb(nid), self.zone_emb(zid)], dim=1).unsqueeze(1).repeat(1, x.size(1), 1)
            x = torch.cat([x, e], dim=-1)
        o, _ = self.gru(x)
        w = torch.softmax(self.att(o), dim=1)
        c = (w * o).sum(1)
        out = [self.cls(c).squeeze(-1)]
        if self.mt:
            out.append(self.reg(c).squeeze(-1))
        return out

def train_gru(Xtr, ytr, yctr, Xva, yva, Xte, nid_tr, nid_va, nid_te, zid_tr, zid_va, zid_te,
              seed, use_emb=False, mt=False, epochs=80, patience=15):
    torch.manual_seed(seed); np.random.seed(seed)
    sc = StandardScaler().fit(Xtr.reshape(-1, Xtr.shape[2]))
    def scale(a):
        return torch.tensor(sc.transform(a.reshape(-1, a.shape[2])).reshape(a.shape).astype(np.float32))
    Xtr_t, Xva_t, Xte_t = scale(Xtr), scale(Xva), scale(Xte)
    ytr_t = torch.tensor(ytr, dtype=torch.float32); yva_t = torch.tensor(yva, dtype=torch.float32)
    yctr_s = np.log1p(yctr); mu, sd = yctr_s.mean(), yctr_s.std() + 1e-6
    yctr_t = torch.tensor((yctr_s - mu) / sd, dtype=torch.float32)
    nid_tr_t = torch.tensor(nid_tr, dtype=torch.long); nid_va_t = torch.tensor(nid_va, dtype=torch.long)
    nid_te_t = torch.tensor(nid_te, dtype=torch.long)
    zid_tr_t = torch.tensor(zid_tr, dtype=torch.long); zid_va_t = torch.tensor(zid_va, dtype=torch.long)
    zid_te_t = torch.tensor(zid_te, dtype=torch.long)
    pos_w = torch.tensor([(len(ytr) - ytr.sum()) / max(1, ytr.sum())], dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w); mse = nn.MSELoss()
    model = GRUEvent(Xtr.shape[2], n_nodes=int(max(nid_tr.max(), nid_va.max(), nid_te.max()) + 1),
                     n_zones=int(max(zid_tr.max(), zid_va.max(), zid_te.max()) + 1),
                     use_emb=use_emb, mt=mt).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t, yctr_t, nid_tr_t, zid_tr_t), batch_size=32, shuffle=True)
    best_auc, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for xb, yb, cb, nb, zb in loader:
            opt.zero_grad()
            out = model(xb, nb, zb)
            loss = bce(out[0], yb)
            if mt:
                loss = loss + 0.3 * mse(out[1], cb)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xva_t, nid_va_t, zid_va_t)[0]).numpy()
        auc = roc_auc_score(yva, pv) if len(np.unique(yva)) > 1 else 0.0
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(Xva_t, nid_va_t, zid_va_t)[0]).numpy()
        pt = torch.sigmoid(model(Xte_t, nid_te_t, zid_te_t)[0]).numpy()
    return pv, pt

# ================= 6. 主循环 =================
rows = []
PRED = []

def add_preds(fold_name, model_name, dte, pte):
    tmp = dte[['node', 'zone', 'month', 'y_cum']].copy()
    tmp['prob'] = np.asarray(pte).ravel()
    tmp['model'] = model_name
    tmp['fold'] = fold_name
    PRED.append(tmp)
t0 = time.time()
for fold in FOLDS:
    tr, va, te = masks(fold)
    print(f"\n=== {fold['name']} === tr {tr.sum()} va {va.sum()} te {te.sum()} "
          f"test_pos {int(y[te].sum())}")
    dtr, dva, dte = meta[tr].reset_index(drop=True), meta[va].reset_index(drop=True), meta[te].reset_index(drop=True)
    Xtr, Xva, Xte = Xt[tr], Xt[va], Xt[te]
    Wtr, Wva, Wte = Xw[tr], Xw[va], Xw[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    yctr = yc[tr]

    # --- 基线 ---
    p_tr = dtr['y_cum'].shift(0) * 0  # placeholder
    last3_tr = Xt[tr, 0]; last3_va = Xt[va, 0]; last3_te = Xt[te, 0]
    pu = [(last3_tr, last3_va, last3_te, 'Persistence')]
    s_va, s_te = seasonal_scores(dtr, dva), seasonal_scores(dtr, dte)
    pu.append((None, s_va, s_te, 'Seasonal'))
    pu.append((None, season_rule(dva), season_rule(dte), 'SeasonRule'))

    for ptr, pva, pte, name in pu:
        if name == 'Persistence':
            pva, pte = last3_va, last3_te
        t_f1, t_r90, vf1 = op_thresholds(yva, pva)
        for op, t in [('maxF1', t_f1), ('R90', t_r90)]:
            sm = sample_metrics(yte, pte, t)
            em = event_metrics(dte, pte, t)
            rows.append(dict(fold=fold['name'], model=name, seed=-1, op=op, thr=t,
                             val_f1=vf1, **sm, **em))
        add_preds(fold['name'], name, dte, pte)

    # --- 树模型 ---
    for name, clf in [
        ('LR', LogisticRegression(max_iter=3000, class_weight='balanced', random_state=SEED)),
        ('RF', RandomForestClassifier(n_estimators=500, max_depth=5, min_samples_leaf=3,
                                      class_weight='balanced_subsample', random_state=SEED, n_jobs=1)),
        ('GBM', GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3,
                                           subsample=0.8, random_state=SEED)),
    ]:
        if name == 'LR':
            sc = StandardScaler().fit(Xtr)
            clf.fit(sc.transform(Xtr), ytr)
            pva, pte = clf.predict_proba(sc.transform(Xva))[:, 1], clf.predict_proba(sc.transform(Xte))[:, 1]
        else:
            clf.fit(Xtr, ytr)
            pva, pte = clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]
        t_f1, t_r90, vf1 = op_thresholds(yva, pva)
        for op, t in [('maxF1', t_f1), ('R90', t_r90)]:
            rows.append(dict(fold=fold['name'], model=name, seed=-1, op=op, thr=t,
                             val_f1=vf1, **sample_metrics(yte, pte, t), **event_metrics(dte, pte, t)))
        add_preds(fold['name'], name, dte, pte)
        if name == 'RF':
            rf_pva, rf_pte = pva, pte
        if name == 'GBM':
            gbm_pva, gbm_pte = pva, pte

    # --- GRU 系列 ---
    nid = meta['node'].map({n: i for i, n in enumerate(sorted(meta['node'].unique()))}).values
    zid = meta['zc'].values
    for cfg, name in [((False, False), 'GRU-Clf'), ((False, True), 'GRU-MT')]:
        use_emb, mt = cfg
        pva_list, pte_list = [], []
        for seed in SEEDS:
            pva_s, pte_s = train_gru(Wtr, ytr, yctr, Wva, yva, Wte,
                                     nid[tr], nid[va], nid[te], zid[tr], zid[va], zid[te],
                                     seed, use_emb=use_emb, mt=mt)
            pva_list.append(pva_s); pte_list.append(pte_s)
            t_f1, t_r90, vf1 = op_thresholds(yva, pva_s)
            for op, t in [('maxF1', t_f1), ('R90', t_r90)]:
                rows.append(dict(fold=fold['name'], model=name, seed=seed, op=op, thr=t,
                                 val_f1=vf1, **sample_metrics(yte, pte_s, t), **event_metrics(dte, pte_s, t)))
            add_preds(fold['name'], f'{name}_s{seed}', dte, pte_s)
        pva, pte = np.mean(pva_list, 0), np.mean(pte_list, 0)
        t_f1, t_r90, vf1 = op_thresholds(yva, pva)
        for op, t in [('maxF1', t_f1), ('R90', t_r90)]:
            rows.append(dict(fold=fold['name'], model=name, seed=-1, op=op, thr=t,
                             val_f1=vf1, **sample_metrics(yte, pte, t), **event_metrics(dte, pte, t)))
        add_preds(fold['name'], name, dte, pte)
        if name == 'GRU-MT':
            gru_pva, gru_pte = pva, pte

    # --- 集成：RF + GRU-MT（秩平均）---
    def rank_avg(a, b):
        ra = pd.Series(a).rank(pct=True).values
        rb = pd.Series(b).rank(pct=True).values
        return (ra + rb) / 2
    ens_pva, ens_pte = rank_avg(rf_pva, gru_pva), rank_avg(rf_pte, gru_pte)
    t_f1, t_r90, vf1 = op_thresholds(yva, ens_pva)
    for op, t in [('maxF1', t_f1), ('R90', t_r90)]:
        rows.append(dict(fold=fold['name'], model='RF+GRU', seed=-1, op=op, thr=t,
                         val_f1=vf1, **sample_metrics(yte, ens_pte, t), **event_metrics(dte, ens_pte, t)))
    add_preds(fold['name'], 'RF+GRU', dte, ens_pte)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, 'results_event.csv'), index=False, encoding='utf-8-sig')
if PRED:
    pd.concat(PRED, ignore_index=True).to_csv(os.path.join(OUT, 'test_predictions.csv'), index=False, encoding='utf-8-sig')

# 汇总（按模型 × 工作点）
Rfinal = R[R.seed == -1].copy()
summ = (Rfinal.groupby(['model', 'op'])[['auc', 'ap', 'f1', 'prec', 'rec', 'hit_rate',
                                         'early_hit_rate', 'false_alarms', 'alarm_months', 'mean_lead']]
        .agg(['mean', 'std']).round(3))
summ.to_csv(os.path.join(OUT, 'summary_event.csv'), encoding='utf-8-sig')

print('\n' + '=' * 100)
print('【按折明细】')
print(Rfinal[['fold', 'model', 'op', 'auc', 'ap', 'f1', 'prec', 'rec', 'hit_rate',
              'early_hit_rate', 'false_alarms', 'alarm_months', 'mean_lead']].round(3).to_string(index=False))
print('\n' + '=' * 100)
print('【模型汇总 mean±std（每折汇总）】')
for op in ['maxF1', 'R90']:
    print(f'\n--- operating point: {op} ---')
    sub = Rfinal[Rfinal.op == op].groupby('model')[['auc', 'ap', 'f1', 'prec', 'rec', 'hit_rate',
                                                    'early_hit_rate', 'false_alarms', 'mean_lead']].agg(['mean', 'std']).round(3)
    print(sub.to_string())

print('\n' + '=' * 100)
print('【GRU 种子稳定性（fold×seed 汇总）】')
for model in ['GRU-Clf', 'GRU-MT']:
    sub = R[(R.model == model) & (R.seed >= 0)]
    for op in ['maxF1', 'R90']:
        s = sub[sub.op == op]
        print(f'{model} {op}: AUC {s.auc.mean():.3f}±{s.auc.std():.3f}, '
              f'AP {s.ap.mean():.3f}±{s.ap.std():.3f}, F1 {s.f1.mean():.3f}±{s.f1.std():.3f}, '
              f'hit {s.hit_rate.mean():.3f}±{s.hit_rate.std():.3f}')

print(f'\n[done] {time.time() - t0:.1f}s  ->  {OUT}/results_event.csv, summary_event.csv')
