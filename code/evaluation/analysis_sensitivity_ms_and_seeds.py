"""
Sensitivity analyses: one disease identifier, and seed coverage (Section 2.6).

Part A recomputes the neurological and overall aggregates with a single disease identifier excluded,
to show that no conclusion depends on that one term. Part B stratifies the evaluated diseases by the
number of disease-associated seed proteins, which measures how much disease-specific evidence the
model receives. The seed strata are small and their confidence intervals are wide, so they are
reported as supporting evidence rather than as a conclusion.

Usage:  NEURO_WINDOW=test HORIZON=long python analysis_sensitivity_ms_and_seeds.py <outdir>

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
MS_TERM = 'EFO_0803536'
SRC = {'R1_noamb': f'{C.OUT}/scores/R1_tm8y_noamb', 'GLOB_recent': f'{C.OUT}/scores/GLOB_recent'}
files = {m: sorted(glob.glob(f'{p}/s*.npy')) for m, p in SRC.items()}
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
nseed = np.array([len(ctx['seeds'].get(d, [])) for d in ev])
MET = ['auprc', 'recall@100', 'hits@10']
per = {}
for m in SRC:
    rows = [np.array([[E.rank_metrics(np.asarray(np.load(f, mmap_mode='r')[did[d]]), *V[d], np.random.default_rng(did[d]))[k]
                       for k in MET] for d in ev]) for f in files[m]]
    per[m] = pd.DataFrame(np.array(rows).mean(0), index=ev, columns=MET)
A, B = per['R1_noamb'], per['GLOB_recent']


def blk(sel, label):
    """Aggregate one subset of diseases and compare the model with clinical momentum on it.

    `sel` is a boolean mask over the evaluated diseases. Returns a dict with the macro metrics of
    both methods, the paired bootstrap difference and confidence interval for each metric, and the
    disease-level AUPRC win rate, or None if the subset is empty. Also prints one summary line.
    """
    if sel.sum() == 0: return None
    o = {'label': label, 'n_dis': int(sel.sum()), 'n_pos': int(npos[sel].sum()),
         'R1_noamb': {k: float(A[k].values[sel].mean()) for k in MET},
         'GLOB_recent': {k: float(B[k].values[sel].mean()) for k in MET}}
    for k in MET:
        d_, lo, hi, p = E.boot_diff(A[k].values[sel], B[k].values[sel], B=2000, seed=0)
        o[k] = dict(d=d_, lo=lo, hi=hi, p=p)
    w = int((A['auprc'].values[sel] > B['auprc'].values[sel]).sum())
    o['winrate_auprc'] = dict(wins=w, n=int(sel.sum()), rate=w / int(sel.sum()))
    print('%-34s n=%3d pos=%4d | auprc d=%+.4f CI[%+.4f,%+.4f] | rec100 d=%+.4f CI[%+.4f,%+.4f] | win %.3f'
          % (label, o['n_dis'], o['n_pos'], o['auprc']['d'], o['auprc']['lo'], o['auprc']['hi'],
             o['recall@100']['d'], o['recall@100']['lo'], o['recall@100']['hi'], o['winrate_auprc']['rate']), flush=True)
    return o


res = {'evaluation': EV, 'n_dis_total': len(ev), 'ms_term': MS_TERM,
       'ms_term_in_eval': bool(MS_TERM in ev), 'ms_term_in_neuro': bool(MS_TERM in neuro),
       'ms_term_npos': int(npos[ev.index(MS_TERM)]) if MS_TERM in ev else 0,
       'ms_term_nseed': int(nseed[ev.index(MS_TERM)]) if MS_TERM in ev else 0}
print('== (A) neurological aggregates, with and without %s ==' % MS_TERM, flush=True)
res['neuro_all'] = blk(isn, 'neurological, all')
res['neuro_ex_ms'] = blk(isn & (np.array(ev) != MS_TERM), 'neurological, excluding the MS term')
res['all_diseases'] = blk(np.ones(len(ev), bool), 'all diseases')
res['all_ex_ms'] = blk(np.array(ev) != MS_TERM, 'all diseases, excluding the MS term')
print('== (B) stratification by disease-associated seed coverage ==', flush=True)
res['seed_strata'] = {}
for lab, sel in (('no_seeds', nseed == 0), ('seeds_1_9', (nseed >= 1) & (nseed <= 9)),
                 ('seeds_10_49', (nseed >= 10) & (nseed <= 49)), ('seeds_50plus', nseed >= 50),
                 ('seeds_any', nseed >= 1)):
    o = blk(sel, 'seed coverage: ' + lab)
    if o: res['seed_strata'][lab] = o
res['seed_counts'] = dict(min=int(nseed.min()), median=float(np.median(nseed)), max=int(nseed.max()),
                          n_zero=int((nseed == 0).sum()))
res['secs'] = time.time() - t0
json.dump(res, open(f'{OUT}/sens_{EV}.json', 'w'), indent=1)
print('written', f'{OUT}/sens_{EV}.json', '%.0fs' % res['secs'], flush=True)
