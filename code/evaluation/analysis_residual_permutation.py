"""
Residual-only disease permutation (Section 2.4).

Each disease keeps its own clinical prior and only the learned residual is replaced by the residual
of a randomly chosen different disease. A residual that depended only on protein identity would be
identical across diseases, so this permutation would leave every metric unchanged. Any loss of
performance is therefore attributable to the disease-specific part of the residual.

The residual is recovered from the stored scores as h = s - a g, so no retraining is needed. The
p value is one-sided and bounded below by 1 / (NPERM + 1).

Usage:  NEURO_WINDOW=test HORIZON=long NPERM=200 python analysis_residual_permutation.py <outdir>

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
W = C.WINDOW; HOR = os.environ.get('HORIZON', 'long'); NPERM = int(os.environ.get('NPERM', 200))
ctx = C.load(); n = ctx['n']; did = ctx['did']; pool = ctx['pool']; gidx = ctx['idx']
SC = f'{C.OUT}/scores'; HEND = pd.Timestamp('2025-06-01')

# ---- clinical prior g and the fitted scaling coefficient a, exactly as in the model
G = np.load(f'{C.OUT}/G_LRO.npy'); g = np.log1p(G * ctx['n_glob_dis']).astype(np.float32)
meta = json.load(open(f'{SC}/R1_tm8y_noamb.json'))
assert meta['args']['mixw'] is False, 'mixw on: gv != gfeat, h cannot be recovered this way'
files = sorted(glob.glob(f'{SC}/R1_tm8y_noamb/s*.npy'))
A = [meta[f'seed{f.split("/s")[-1][:-4]}']['a'] for f in files]
print('seeds', len(files), 'a', [round(x, 4) for x in A], flush=True)

# ---- evaluation cohort
date = {}
if HOR == '2y':
    L = dp.bundle('test', 'labels_strict'); L = L[L.targetId.isin(gidx)]
    date = {(d, gidx[t]): x for d, t, x in zip(L.disease_2609, L.targetId, L.first_ph2p_date)}
V = {}
for d in ctx['evald']:
    m = C3.cand_mask(ctx, d, 'strict'); ps = [p for p in ctx['pos'].get(d, []) if m[p]]
    if HOR == '2y': ps = [p for p in ps if date.get((d, p), HEND) < HEND]
    if ps: V[d] = (m, np.array(ps, int))
ev = list(V); print(HOR, 'diseases', len(ev), 'positives', sum(len(V[d][1]) for d in ev), flush=True)
GR = np.load(f'{SC}/GLOB_recent/s0.npy', mmap_mode='r')
base = np.array([E.rank_metrics(np.asarray(GR[did[d]]), *V[d], np.random.default_rng(did[d]))['auprc'] for d in ev])


def macro(Smats):
    """Smats: list over seeds of (NB,n). -> (macro auprc, winrate vs GLOB_recent, macro recall@100)"""
    P = []
    for S in Smats:
        P.append(np.array([[E.rank_metrics(S[did[d]], *V[d], np.random.default_rng(did[d]))[k]
                            for k in ('auprc', 'recall@100')] for d in ev]))
    M = np.mean(P, 0)
    return float(M[:, 0].mean()), float((M[:, 0] > base).mean()), float(M[:, 1].mean())


H = [np.load(f).astype(np.float32) - a * g for f, a in zip(files, A)]
S_true = [a * g + h for h, a in zip(H, A)]
act = macro(S_true)
print('actual  auprc %.4f win %.3f rec100 %.4f' % act, flush=True)

rng = np.random.default_rng(0); jev = np.array([did[d] for d in ev]); npool = len(pool)
rows = []
for b in range(NPERM):
    don = rng.integers(0, npool, len(jev))
    bad = don == jev
    while bad.any(): don[bad] = rng.integers(0, npool, bad.sum()); bad = don == jev
    Sp = []
    for h, a in zip(H, A):
        s = (a * g).copy(); s[jev] = a * g[jev] + h[don]; Sp.append(s)
    rows.append(macro(Sp))
    if b % 20 == 0: print('perm', b, 'auprc %.4f win %.3f rec %.4f' % rows[-1], '%.0fs' % (time.time() - t0), flush=True)
R = np.array(rows)
res = {'window': W, 'horizon': HOR, 'n_dis': len(ev), 'n_perm': NPERM, 'seeds': len(files), 'a': A}
for i, k in enumerate(('auprc', 'winrate', 'recall@100')):
    res[k] = dict(actual=act[i], perm_mean=float(R[:, i].mean()), perm_sd=float(R[:, i].std()),
                  perm_lo=float(np.percentile(R[:, i], 2.5)), perm_hi=float(np.percentile(R[:, i], 97.5)),
                  p_one_sided=float((1 + (R[:, i] >= act[i]).sum()) / (NPERM + 1)))
    print(k, res[k], flush=True)
res['secs'] = time.time() - t0
json.dump(res, open(f'{OUT}/residperm_{HOR}.json', 'w'), indent=1)
print('written', f'{OUT}/residperm_{HOR}.json', flush=True)
