"""
Main evaluation over one temporal window: computes disease-level metrics for every stored score
matrix, macro-averages them with equal weight per disease, and reports paired bootstrap confidence
intervals, win rates and the subgroup decompositions used in the article.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import os, sys, glob, json, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
ROOT = os.environ.get('DKG_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, 'code', 'graph_construction'))
import context_window as C, context_base as C3, metrics as E, data_paths as dp
t0 = time.time(); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); SPEC = '--spec' in sys.argv
W = C.WINDOW; HOR = os.environ.get('HORIZON', 'long'); assert HOR in ('long', '2y') and (HOR == 'long' or W == 'test')
EV = {'val': 'val', 'wm2': 'wm2', 'wm1': 'wm1', 'test': f'test_{HOR}'}[W]
NB = 2000; HEND = pd.Timestamp('2025-06-01')
ctx = C.load(); n = ctx['n']; did = ctx['did']; genes = ctx['genes']; gidx = ctx['idx']; pool = ctx['pool']
SC = f'{C.OUT}/scores'; MY = os.environ.get('DKG_SCORES', f'{ROOT}/scores/{W}'); MYS = f'{MY}/scores'

# ---- GLOB_recent_in: GLOB_recent ( formula) from 5-y TM labels with rel_old restricted to input-release pairs (inall)
Yin = np.load(f'{MY}/tm_labels_inall.npz')['Y']; cnt_in = Yin.sum(0).astype(np.float32)
Gs = np.load(f'{SC}/GLOB/s0.npy'); gmax = Gs.max() + 1
os.makedirs(f'{MYS}/GLOB_recent_in', exist_ok=True)
np.save(f'{MYS}/GLOB_recent_in/s0.npy', np.stack([(cnt_in - Yin[j]) + Gs[j] / gmax for j in range(len(pool))]).astype(np.float32))
# sanity: stored GLOB_recent == formula on stored 5-y labels
Ys = np.load(f'{C.OUT}/tm_labels.npz')['Y']; cs = Ys.sum(0).astype(np.float32); GRs = np.load(f'{SC}/GLOB_recent/s0.npy')
gr_ok = bool(np.allclose(GRs, np.stack([(cs - Ys[j]) + Gs[j] / gmax for j in range(len(pool))]), atol=1e-4))
print('GLOB_recent formula reproduces stored scores:', gr_ok, flush=True)

SRC = {'R1_tm8y': [f'{SC}/R1_tm8y'], 'R1_noamb': [f'{SC}/R1_tm8y_noamb'], 'R1_noamb_g16in': [f'{MYS}/R1_noamb_g16in'],
       'R1_noamb_inall': [f'{MYS}/R1_noamb_inall'], 'R1_noamb_repro': [f'{MYS}/R1noamb_repro'],
       'GLOB_recent': [f'{SC}/GLOB_recent'], 'GLOB_recent_in': [f'{MYS}/GLOB_recent_in'], 'GLOB': [f'{SC}/GLOB'],
       'FUSE_GR_OTN': [f'{SC}/FUSE_GR_OTN']}
CTRL = ['nograph', 'nocond', 'noGO', 'noPPI', 'noRx', 'nolit'] + [f'rw{i}' for i in range(5)] + [f'rs{i}' for i in range(5)]
for c in CTRL:
    SRC[f'R1_{c}'] = [f'{SC}/R1_tm8y_{c}']; SRC[f'R1noamb_{c}'] = [f'{MYS}/R1noamb_{c}']
files = {m: sorted(f for d in SRC[m] for f in glob.glob(f'{d}/s*.npy')) for m in SRC}
MODELS = [m for m in SRC if files[m]]
LD = pd.read_parquet(f'{C.OUT}/labels_strict_drugs.parquet')
unit_of = {(d, t): c for d, t, c in zip(LD.disease_2609, LD.targetId, LD.cluster)}
neuro = set(ctx['evald_neuro'])
date = {}
if HOR == '2y':
    L = dp.bundle('test', 'labels_strict'); L = L[L.targetId.isin(gidx)]
    date = {(d, gidx[t]): x for d, t, x in zip(L.disease_2609, L.targetId, L.first_ph2p_date)}
V = {}; late = 0
for d in ctx['evald']:
    m = C3.cand_mask(ctx, d, 'strict'); ps = [p for p in ctx['pos'].get(d, []) if m[p]]
    if HOR == '2y':
        late += sum(1 for p in ps if date.get((d, p), HEND) >= HEND); ps = [p for p in ps if date.get((d, p), HEND) < HEND]
    if ps: V[d] = (m, np.array(ps, int))
ev = list(V); npos = np.array([len(V[d][1]) for d in ev]); isneuro = np.array([d in neuro for d in ev])
le = npos <= 10; gt = ~le; cls12 = npos <= 2; cls3 = npos >= 3
PD = np.concatenate([[i] * k for i, k in enumerate(npos)]).astype(int); PG = np.concatenate([V[d][1] for d in ev])
UNIT = np.array([str(unit_of.get((ev[i], genes[g]), f'na_{i}_{g}')) for i, g in zip(PD, PG)])
print(EV, 'diseases', len(ev), 'positives', int(npos.sum()), 'models', MODELS, flush=True)

MET = ['auprc', 'auroc', 'hits@10', 'recall@100']
per = {}; vals = {}; seedmac = {}
for mname in MODELS:
    rows = []; pv = []
    for f in files[mname]:
        S = np.load(f, mmap_mode='r'); assert S.shape == (len(pool), n), (f, S.shape)
        r_ = []; ppv = []
        for d in ev:
            j = did[d]; m, ps = V[d]; sj = np.asarray(S[j]); mt = E.rank_metrics(sj, m, ps, np.random.default_rng(j))
            r_.append([mt[k] for k in MET])
            cand = np.where(m)[0]; rk = E._ranks(sj[cand].astype(np.float64), np.random.default_rng(j))
            pm = np.zeros(n, int); pm[cand] = rk; rr = pm[ps]; o = np.argsort(rr, kind='stable'); vv = np.empty(len(rr))
            vv[o] = np.arange(1, len(rr) + 1) / rr[o]; ppv.append(vv)
        rows.append(np.array(r_)); pv.append(np.concatenate(ppv))
    A = np.array(rows)
    per[mname] = pd.DataFrame(A.mean(0), index=ev, columns=MET); vals[mname] = np.mean(pv, 0)
    seedmac[mname] = A[:, :, 0].mean(1).tolist()
print('metrics done %.0fs' % (time.time() - t0), flush=True)


def dboot(a, b):
    """Paired disease bootstrap of a minus b, returned together with both means and the count."""
    d, lo, hi, p = E.boot_diff(a, b, B=NB, seed=0); return dict(A=float(np.mean(a)), B=float(np.mean(b)), d=d, lo=lo, hi=hi, p=p, n=int(len(a)))


def cboot(A, B, sel):
    """Cluster bootstrap of the macro difference, resampling units rather than diseases.

    A disease-level bootstrap treats diseases as independent, which they are not when several
    disease identifiers describe the same clinical entity or share the same positives. This
    resamples whole units with replacement and recomputes the macro average by weighting each
    disease by how many times its unit was drawn, so correlated diseases move together.
    """
    sp_ = sel[PD]; di = PD[sp_]; dd, di = np.unique(di, return_inverse=True); nd = len(dd)
    uu, ui = np.unique(UNIT[sp_], return_inverse=True); xa = vals[A][sp_]; xb = vals[B][sp_]
    def mac(w, x):
        """Weighted macro average: average within each disease, then across diseases."""
        num = np.bincount(di, w * x, nd); den = np.bincount(di, w, nd); ok = den > 0; return (num[ok] / den[ok]).mean()
    obs = mac(np.ones(len(di)), xa) - mac(np.ones(len(di)), xb); rng = np.random.default_rng(0); bs = np.empty(NB)
    for b in range(NB):
        w = np.bincount(rng.integers(0, len(uu), len(uu)), minlength=len(uu))[ui].astype(float); bs[b] = mac(w, xa) - mac(w, xb)
    return dict(d=float(obs), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n_units=int(len(uu)))


def winrate(a, b):
    """Disease-level win rate of a over b, with a sign test and a Wilcoxon signed-rank test.

    Exact ties are excluded from the rate and counted separately, because a tie is uninformative
    about which method ranks better rather than evidence for either.
    """
    dd = a - b; nz = dd[np.abs(dd) > 1e-12]; w, l = int((nz > 0).sum()), int((nz < 0).sum())
    return dict(win=w, loss=l, tie=int(len(dd) - w - l), rate=w / max(1, w + l), sign_p=float(binomtest(w, w + l, 0.5).pvalue) if w + l else 1.0,
                wilcoxon_p=float(wilcoxon(nz).pvalue) if len(nz) > 5 else None)


SUB = {'all': np.ones(len(ev), bool), 'le10': le, 'gt10': gt, 'neuro': isneuro, 'cls12': cls12, 'cls3': cls3,
       'neuro_cls12': isneuro & cls12}
res = dict(evaluation=EV, window=W, horizon=HOR, n_dis=len(ev), n_pos=int(npos.sum()), n_le10=int(le.sum()), n_gt10=int(gt.sum()),
           n_neuro=int(isneuro.sum()), late_pairs_kept_as_negatives=late, glob_recent_formula_ok=gr_ok,
           models=MODELS, n_seeds={m: len(files[m]) for m in MODELS}, seed_macro=seedmac, abs={}, cmp={})
for m in MODELS:
    res['abs'][m] = {k: float(per[m].auprc.values[s].mean()) if s.sum() else None for k, s in SUB.items()}
    res['abs'][m].update(recall100=float(per[m]['recall@100'].mean()), hits10=float(per[m]['hits@10'].mean()))
PAIRS = [(x, 'R1_noamb') for x in ('R1_noamb_g16in', 'R1_noamb_inall', 'R1_noamb_repro', 'R1_tm8y')]
PAIRS += [(x, r) for x in ('R1_tm8y', 'R1_noamb', 'R1_noamb_g16in', 'R1_noamb_inall') for r in ('GLOB_recent', 'GLOB_recent_in')]
PAIRS += [('GLOB_recent_in', 'GLOB_recent')]
PAIRS += [('R1_tm8y', 'R1_nograph'), ('R1_noamb', 'R1noamb_nograph')]
PAIRS += [(f'R1noamb_{c}', 'R1_noamb') for c in CTRL] + [(f'R1_{c}', 'R1_tm8y') for c in CTRL]
for A_, B_ in PAIRS:
    if A_ not in per or B_ not in per: continue
    c = {}
    for k, s in SUB.items():
        if s.sum() < 2: c[k] = dict(n=int(s.sum())); continue
        a, b = per[A_].auprc.values[s], per[B_].auprc.values[s]
        c[k] = dict(auprc=dboot(a, b), win=winrate(a, b))
        if k in ('all', 'le10', 'gt10', 'cls12', 'neuro_cls12'): c[k]['auprc_cluster'] = cboot(A_, B_, s)
    c['recall100'] = dboot(per[A_]['recall@100'].values, per[B_]['recall@100'].values)
    c['recall100_neuro'] = dboot(per[A_]['recall@100'].values[isneuro], per[B_]['recall@100'].values[isneuro])
    res['cmp'][f'{A_}__vs__{B_}'] = c
# S1-S4 ( definitions) for every main model vs GLOB_recent (and vs GLOB_recent_in)
for ref in ('GLOB_recent', 'GLOB_recent_in'):
    for m in ('R1_tm8y', 'R1_noamb', 'R1_noamb_g16in', 'R1_noamb_inall'):
        k = f'{m}__vs__{ref}'
        if k not in res['cmp']: continue
        q = res['cmp'][k]
        res.setdefault('S', {})[k] = dict(
            S1=dict(**q['cls12']['auprc'], pass_=bool(q['cls12']['auprc']['lo'] > 0)),
            S2=dict(**q['cls3']['auprc'], pass_=bool(q['cls3']['auprc']['hi'] < 0)),
            S3=dict(**q['all']['win'], pass_=bool(q['all']['win']['rate'] > 0.5 and (q['all']['win']['wilcoxon_p'] or 1) < 0.05)),
            S4=dict(**q['neuro_cls12']['auprc'], wins=q['neuro_cls12']['win']['win'], losses=q['neuro_cls12']['win']['loss'],
                    pass_=bool(q['neuro_cls12']['auprc']['lo'] > 0)))

# ---- within-GLOB_recent-stratum AUROC (/ definition: 5-seed ENSEMBLE scores, deciles of 5-y TM counts) - long horizon only
if HOR == 'long':
    s_rec = np.zeros(n, int); nz = cs > 0; s_rec[nz] = pd.qcut(cs[nz], 10, labels=False, duplicates='drop') + 1
    SM = {m: np.mean([np.load(f) for f in files[m]], 0) for m in ('R1_tm8y', 'R1_noamb', 'R1_noamb_g16in', 'R1_noamb_inall',
                                                                    'R1_nograph', 'R1noamb_nograph', 'FUSE_GR_OTN') if m in files and files[m]}
    for view, cv in (('all', ctx), ('neuro', C.neuro_view(ctx))):
        st = {m: E.strat_auroc(SM[m], cv, 'strict', s_rec)[0] for m in SM}
        for A_, B_ in [('R1_tm8y', 'FUSE_GR_OTN'), ('R1_noamb', 'FUSE_GR_OTN'), ('R1_noamb_g16in', 'FUSE_GR_OTN'), ('R1_noamb_inall', 'FUSE_GR_OTN'),
                       ('R1_tm8y', 'R1_nograph'), ('R1_noamb', 'R1noamb_nograph'), ('R1_noamb', 'R1_nograph')]:
            if A_ not in st or B_ not in st: continue
            a, b = st[A_], st[B_]; ix = a.index[a.notna() & b.loc[a.index].notna()]
            d, lo, hi, p = E.boot_diff(a.loc[ix].values, b.loc[ix].values, B=2000, seed=0)
            res.setdefault('recentstrat', {})[f'{view}/{A_}/vs_{B_}'] = dict(d=d, lo=lo, hi=hi, p=p, n=int(len(ix)))
# ---- donor permutation + protein main effect (.eval_scores definitions; GPU)
if SPEC and HOR == 'long':
    import permutation_controls as TE
    for m in ('R1_tm8y', 'R1_noamb', 'R1_noamb_g16in'):
        if m not in files or not files[m]: continue
        for view, cv in (('all', ctx), ('neuro', C.neuro_view(ctx))):
            o = TE.eval_scores(files[m], cv)
            res.setdefault('spec', {})[f'{view}/{m}'] = dict(actual=float(o['strict'].auprc.mean()), **o['perm'], **o['cross'],
                                                             p_seeds=[s['p'] for s in o['perm_seed']])
            print('spec', view, m, round(o['perm']['actual_macro'], 4), round(o['perm']['perm_macro_mean'], 4), o['perm']['p_max'], flush=True)
json.dump(res, open(f'{OUT}/eval_{EV}.json', 'w'), indent=1); print('saved', EV, '%.0fs' % (time.time() - t0), flush=True)
