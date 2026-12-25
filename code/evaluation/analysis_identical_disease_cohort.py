"""
Re-aggregation on the identical disease cohort (Section 2.2).

The two test horizons, two years and extended, evaluate different sets of diseases, because a
disease enters the two-year cohort only if one of its positives has an early enough first clinical
date. A change in the direction of the macro AUPRC difference between the two horizons therefore
cannot be read as an effect of follow-up duration alone. This script re-aggregates the stored
scores on the intersection of the two cohorts, so that the two horizons are compared on exactly the
same diseases.

Usage:  NEURO_WINDOW=test python analysis_identical_disease_cohort.py <outdir>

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
assert C.WINDOW == 'test'
NB = 2000; HEND = pd.Timestamp('2025-06-01')
ctx = C.load(); n = ctx['n']; did = ctx['did']; genes = ctx['genes']; pool = ctx['pool']; gidx = ctx['idx']
SC = f'{C.OUT}/scores'; MY = os.environ.get('DKG_SCORES', f'{ROOT}/scores/test'); MYS = f'{MY}/scores'
neuro = set(ctx['evald_neuro'])

Yin = np.load(f'{MY}/tm_labels_inall.npz')['Y']; cnt_in = Yin.sum(0).astype(np.float32)
Gs = np.load(f'{SC}/GLOB/s0.npy'); gmax = Gs.max() + 1
os.makedirs(f'{MYS}/GLOB_recent_in', exist_ok=True)
np.save(f'{MYS}/GLOB_recent_in/s0.npy', np.stack([(cnt_in - Yin[j]) + Gs[j] / gmax for j in range(len(pool))]).astype(np.float32))
SRC = {'R1_noamb': f'{SC}/R1_tm8y_noamb', 'GLOB_recent': f'{SC}/GLOB_recent',
       'GLOB_recent_in': f'{MYS}/GLOB_recent_in', 'GLOB': f'{SC}/GLOB'}
files = {m: sorted(glob.glob(f'{p}/s*.npy')) for m, p in SRC.items()}
MODELS = [m for m in SRC if files[m]]

L = dp.bundle('test', 'labels_strict'); L = L[L.targetId.isin(gidx)]
date = {(d, gidx[t]): x for d, t, x in zip(L.disease_2609, L.targetId, L.first_ph2p_date)}


def cohort(hor):
    """Build the evaluation cohort for one horizon.

    Returns {disease: (candidate mask, positive indices)} for every disease that has at least one
    positive inside its mask. Under the two-year horizon a positive also has to have a first
    clinical date before HEND, which is why the two horizons evaluate different sets of diseases.
    """
    V = {}
    for d in ctx['evald']:
        m = C3.cand_mask(ctx, d, 'strict'); ps = [p for p in ctx['pos'].get(d, []) if m[p]]
        if hor == '2y': ps = [p for p in ps if date.get((d, p), HEND) < HEND]
        if ps: V[d] = (m, np.array(ps, int))
    return V


MET = ['auprc', 'auroc', 'hits@10', 'recall@100']


def permodel(V, ev):
    """Per-disease metrics for every model, averaged over seeds.

    Returns {model: DataFrame indexed by disease with one column per metric}. Scores are memory
    mapped because each seed file holds one row per pool disease over every protein.
    """
    per = {}
    for mname in MODELS:
        rows = []
        for f in files[mname]:
            S = np.load(f, mmap_mode='r'); assert S.shape == (len(pool), n)
            rows.append(np.array([[E.rank_metrics(np.asarray(S[did[d]]), *V[d], np.random.default_rng(did[d]))[k]
                                   for k in MET] for d in ev]))
        per[mname] = pd.DataFrame(np.array(rows).mean(0), index=ev, columns=MET)
    return per


V2, VL = cohort('2y'), cohort('long')
common = [d for d in VL if d in V2]
res = {'n_2y': len(V2), 'n_long': len(VL), 'n_common': len(common), 'secs': None,
       'only_long': sorted(set(VL) - set(V2)), 'only_2y': sorted(set(V2) - set(VL))}
print('cohorts: 2y %d, long %d, common %d' % (len(V2), len(VL), len(common)), flush=True)

for tag, V in (('2y', V2), ('long', VL)):
    for sub, ev in (('full', list(V)), ('common', common)):
        if sub == 'common' and len(common) == len(V): pass
        per = permodel(V, ev); npos = np.array([len(V[d][1]) for d in ev])
        isn = np.array([d in neuro for d in ev])
        blk = {'n_dis': len(ev), 'n_pos': int(npos.sum()), 'mean_pos': float(npos.mean()),
               'n_neuro': int(isn.sum()), 'macro': {}, 'vs_GLOB_recent': {}}
        for m in MODELS:
            blk['macro'][m] = {k: float(per[m][k].mean()) for k in MET}
        a = per['R1_noamb']; b = per['GLOB_recent']
        for k in MET:
            d_, lo, hi, p = E.boot_diff(a[k].values, b[k].values, B=NB, seed=0)
            blk['vs_GLOB_recent'][k] = dict(d=d_, lo=lo, hi=hi, p=p)
        w = (a['auprc'].values > b['auprc'].values).sum(); t_ = (a['auprc'].values != b['auprc'].values).sum()
        blk['winrate_auprc'] = dict(wins=int(w), ties_excluded=int(len(ev) - t_), n=int(t_), rate=float(w / max(t_, 1)))
 # stratified by positive count
        for lab, sel in (('pos1_2', npos <= 2), ('pos3_10', (npos >= 3) & (npos <= 10)), ('pos_gt10', npos > 10)):
            if sel.sum() == 0: continue
            d_, lo, hi, p = E.boot_diff(a['auprc'].values[sel], b['auprc'].values[sel], B=NB, seed=0)
            blk.setdefault('by_npos', {})[lab] = dict(n=int(sel.sum()), d=d_, lo=lo, hi=hi, p=p)
        res[f'{tag}_{sub}'] = blk
        print(tag, sub, 'dis', len(ev), 'pos', int(npos.sum()),
              'R1', round(blk['macro']['R1_noamb']['auprc'], 4),
              'GR', round(blk['macro']['GLOB_recent']['auprc'], 4),
              'd', round(blk['vs_GLOB_recent']['auprc']['d'], 4),
              'win', round(blk['winrate_auprc']['rate'], 3), flush=True)

res['secs'] = time.time() - t0
json.dump(res, open(f'{OUT}/common_disease.json', 'w'), indent=1)
print('written', f'{OUT}/common_disease.json', '%.0fs' % res['secs'], flush=True)
