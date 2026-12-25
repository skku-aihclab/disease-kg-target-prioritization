"""
Disease-equal weighting of the training objective (Section 2.3).

The training loss is normalised by the total number of positives in a batch, so training is
weighted by positive count, while evaluation weights every disease equally. This script compares
the model of the article with an otherwise identical model trained with the loss averaged within
each disease before being averaged across diseases.

Usage:  NEURO_WINDOW=val python analysis_disease_equal_weighting.py <outdir>

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import os, sys, glob, json, time
import numpy as np, pandas as pd
ROOT = os.environ.get('DKG_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, 'code', 'graph_construction'))
import context_window as C, context_base as C3, metrics as E, data_paths as dp
t0 = time.time(); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
W = C.WINDOW; HOR = os.environ.get('HORIZON', 'long'); EV = {'val': 'val', 'wm2': 'wm2', 'wm1': 'wm1', 'test': f'test_{HOR}'}[W]
ctx = C.load(); n = ctx['n']; did = ctx['did']; pool = ctx['pool']; gidx = ctx['idx']; HEND = pd.Timestamp('2025-06-01')
# Two disease-equally weighted models are available and they are not interchangeable.
#   'same_model'  the model of the article with one change only, the loss averaged within each disease
#                 before being averaged across diseases. Trained for the 2021 window.
#   'other_arch'  a disease-equally weighted model with a different residual architecture, trained for
#                 the 2017, 2019 and 2023 windows.
# Only 'same_model' isolates the effect of the weighting, because only it is architecture-matched.
# 'other_arch' is reported separately as supporting evidence.
SRC = {'R1_noamb': f'{C.OUT}/scores/R1_tm8y_noamb', 'GLOB_recent': f'{C.OUT}/scores/GLOB_recent'}
if W == 'val': SRC['dw_same_model'] = os.environ.get('DKG_SCORES', f'{ROOT}/scores/val') + '/scores/disease_equal_weighting'
else: SRC['dw_other_arch'] = os.environ.get('DKG_SCORES', f'{ROOT}/scores/{W}') + '/scores/disease_equal_weighting'
files = {m: sorted(glob.glob(f'{p}/s*.npy')) for m, p in SRC.items()}
MODELS = [m for m in SRC if files[m]]
print(EV, {m: len(files[m]) for m in MODELS}, flush=True)
date = {}
if HOR == '2y' and W == 'test':
    L = dp.bundle('test', 'labels_strict'); L = L[L.targetId.isin(gidx)]
    date = {(d, gidx[t]): x for d, t, x in zip(L.disease_2609, L.targetId, L.first_ph2p_date)}
V = {}
for d in ctx['evald']:
    m = C3.cand_mask(ctx, d, 'strict'); ps = [p for p in ctx['pos'].get(d, []) if m[p]]
    if date: ps = [p for p in ps if date.get((d, p), HEND) < HEND]
    if ps: V[d] = (m, np.array(ps, int))
ev = list(V); npos = np.array([len(V[d][1]) for d in ev])
MET = ['auprc', 'recall@100']
per = {}
for m in MODELS:
    rows = [np.array([[E.rank_metrics(np.asarray(np.load(f, mmap_mode='r')[did[d]]), *V[d], np.random.default_rng(did[d]))[k]
                       for k in MET] for d in ev]) for f in files[m]]
    per[m] = pd.DataFrame(np.array(rows).mean(0), index=ev, columns=MET)
res = {'evaluation': EV, 'n_dis': len(ev), 'n_pos': int(npos.sum()),
       'macro': {m: {k: float(per[m][k].mean()) for k in MET} for m in MODELS}}
DW = 'dw_same_model' if W == 'val' else 'dw_other_arch'
for A, B in ((DW, 'R1_noamb'), (DW, 'GLOB_recent'), ('R1_noamb', 'GLOB_recent')):
    if A not in per or B not in per: continue
    blk = {}
    for k in MET:
        d_, lo, hi, p = E.boot_diff(per[A][k].values, per[B][k].values, B=2000, seed=0)
        blk[k] = dict(d=d_, lo=lo, hi=hi, p=p)
    w = int((per[A]['auprc'].values > per[B]['auprc'].values).sum())
    blk['winrate_auprc'] = dict(wins=w, n=len(ev), rate=w / len(ev))
    for lab, sel in (('pos1_2', npos <= 2), ('pos3_10', (npos >= 3) & (npos <= 10)), ('pos_le10', npos <= 10), ('pos_gt10', npos > 10)):
        if sel.sum() == 0: continue
        d_, lo, hi, p = E.boot_diff(per[A]['auprc'].values[sel], per[B]['auprc'].values[sel], B=2000, seed=0)
        blk.setdefault('by_npos', {})[lab] = dict(n=int(sel.sum()), d=d_, lo=lo, hi=hi, p=p)
    res[f'{A}__vs__{B}'] = blk
    print(A, 'vs', B, 'auprc d=%.4f CI[%.4f,%.4f]' % (blk['auprc']['d'], blk['auprc']['lo'], blk['auprc']['hi']),
          'rec100 d=%.4f CI[%.4f,%.4f]' % (blk['recall@100']['d'], blk['recall@100']['lo'], blk['recall@100']['hi']),
          'win %.3f' % blk['winrate_auprc']['rate'], flush=True)
json.dump(res, open(f'{OUT}/dw_{EV}.json', 'w'), indent=1)
print('written', f'{OUT}/dw_{EV}.json', '%.0fs' % (time.time() - t0), flush=True)
