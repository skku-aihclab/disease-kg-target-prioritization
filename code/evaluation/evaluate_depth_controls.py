"""
Message-passing depth and hierarchy controls (Section 2.4).

Compares one-, two- and three-layer models, a three-layer model without the ontology hierarchy
relations, and the disease-independent residual. Three layers are required to complete the path from
a protein to an annotated term, onward to a parent term and back to another protein, which two
layers cannot traverse in a single forward pass. Comparing three layers with and without hierarchy
relations therefore isolates what the extra depth can reach through the hierarchy.

Usage:  NEURO_WINDOW=test HORIZON=long python evaluate_depth_controls.py <outdir>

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
W = C.WINDOW; HOR = os.environ.get('HORIZON', 'long'); EV = f'{W}_{HOR}' if W == 'test' else W
ctx = C.load(); n = ctx['n']; did = ctx['did']; pool = ctx['pool']; gidx = ctx['idx']; HEND = pd.Timestamp('2025-06-01')
MY = os.environ.get('DKG_SCORES', f'{ROOT}/scores/{W}') + '/scores'
SRC = {'R1_noamb': f'{C.OUT}/scores/R1_tm8y_noamb', 'GLOB_recent': f'{C.OUT}/scores/GLOB_recent',
       'R1_nodis': f'{MY}/R1_nodis', 'R1_L1': f'{MY}/R1_L1', 'R1_L3': f'{MY}/R1_L3', 'R1_L3_nohier': f'{MY}/R1_L3_nohier'}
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
neuro = set(ctx['evald_neuro']); isn = np.array([d in neuro for d in ev])
MET = ['auprc', 'auroc', 'recall@100', 'hits@10']
per = {}
for m in MODELS:
    rows = [np.array([[E.rank_metrics(np.asarray(np.load(f, mmap_mode='r')[did[d]]), *V[d], np.random.default_rng(did[d]))[k]
                       for k in MET] for d in ev]) for f in files[m]]
    per[m] = pd.DataFrame(np.array(rows).mean(0), index=ev, columns=MET)
    print('  %-13s n_seeds=%d macro auprc %.4f rec100 %.4f' % (m, len(files[m]), per[m]['auprc'].mean(), per[m]['recall@100'].mean()), flush=True)
res = {'evaluation': EV, 'n_dis': len(ev), 'n_pos': int(npos.sum()), 'n_neuro': int(isn.sum()),
       'n_seeds': {m: len(files[m]) for m in MODELS},
       'macro': {m: {k: float(per[m][k].mean()) for k in MET} for m in MODELS}}
PAIRS = [('R1_noamb', 'R1_nodis'), ('R1_noamb', 'GLOB_recent'), ('R1_nodis', 'GLOB_recent'),
         ('R1_L3', 'R1_noamb'), ('R1_L1', 'R1_noamb'), ('R1_L3', 'R1_L3_nohier'), ('R1_L3_nohier', 'R1_noamb')]
for A, B in PAIRS:
    if A not in per or B not in per: continue
    blk = {}
    for k in MET:
        d_, lo, hi, p = E.boot_diff(per[A][k].values, per[B][k].values, B=2000, seed=0)
        blk[k] = dict(d=d_, lo=lo, hi=hi, p=p)
    w = int((per[A]['auprc'].values > per[B]['auprc'].values).sum())
    blk['winrate_auprc'] = dict(wins=w, n=len(ev), rate=w / len(ev))
    for lab, sel in (('pos1_2', npos <= 2), ('pos3_10', (npos >= 3) & (npos <= 10)), ('pos_gt10', npos > 10), ('neuro', isn)):
        if sel.sum() == 0: continue
        d_, lo, hi, p = E.boot_diff(per[A]['auprc'].values[sel], per[B]['auprc'].values[sel], B=2000, seed=0)
        blk.setdefault('by_group', {})[lab] = dict(n=int(sel.sum()), d=d_, lo=lo, hi=hi, p=p)
    res[f'{A}__vs__{B}'] = blk
    print('%-14s vs %-14s auprc d=%+.4f CI[%+.4f,%+.4f] | rec100 d=%+.4f CI[%+.4f,%+.4f] | win %.3f'
          % (A, B, blk['auprc']['d'], blk['auprc']['lo'], blk['auprc']['hi'],
             blk['recall@100']['d'], blk['recall@100']['lo'], blk['recall@100']['hi'], blk['winrate_auprc']['rate']), flush=True)
json.dump(res, open(f'{OUT}/eval_{EV}.json', 'w'), indent=1)
print('written', f'{OUT}/eval_{EV}.json', '%.0fs' % (time.time() - t0), flush=True)
