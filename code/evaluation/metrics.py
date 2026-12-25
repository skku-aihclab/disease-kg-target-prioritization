"""
Ranking metrics (AUPRC, AUROC, Recall@K, Hits@K), the disease-level paired bootstrap, and the
druggability-stratified AUROC used as a control. Ties are broken at random with a fixed per-disease
seed so that repeated evaluations of the same scores agree exactly.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import numpy as np, pandas as pd
from scipy.stats import rankdata

KS = (10, 50, 100)


def _ranks(s, rng):
    """Rank scores with 1 as the best rank, breaking ties at random.

    Ties are frequent because many candidates share a prior value of zero, and breaking them by
    array order would favour whichever protein happens to come first. A uniform jitter is used as
    the secondary sort key, drawn from `rng`, which callers seed per disease so that repeated
    evaluations of the same score matrix agree exactly.
    """
    jit = rng.random(len(s))
    order = np.lexsort((jit, -s))
    rk = np.empty(len(s), int); rk[order] = np.arange(1, len(s) + 1); return rk


def rank_metrics(score, mask, pos, rng=None):
    """Ranking metrics for one disease.

    Args:
        score: scores for every protein in the graph, for this one disease.
        mask:  boolean candidate mask. Proteins outside it are not ranked at all, which is how
               already-established targets are excluded from the evaluation.
        pos:   indices of the positive proteins. Positives outside the mask are dropped.
        rng:   random generator used for tie-breaking, seeded per disease by the caller.

    Returns:
        dict with auprc, auroc, npos, ncand, hits@K and recall@K for K in KS, and prec@R, or None
        if no positive survives the mask. AUPRC is the mean of precision at the rank of each
        positive, and AUROC is computed from the same ranks, so both come from one ranking pass.
    """
    rng = rng or np.random.default_rng(0)
    cand = np.where(mask)[0]
    pos = np.asarray([p for p in pos if mask[p]], int)
    if len(pos) == 0: return None
    rk = _ranks(score[cand].astype(np.float64), rng)
    pm = np.zeros(len(mask), int); pm[cand] = rk
    r = np.sort(pm[pos]); j = np.arange(1, len(r) + 1); nneg = len(cand) - len(r)
    out = dict(auprc=float(np.mean(j / r)), auroc=float(1 - np.mean((r - j) / nneg)), npos=len(r), ncand=len(cand))
    for K in KS:
        out[f'hits@{K}'] = float((r <= K).any()); out[f'recall@{K}'] = float(np.mean(r <= K))
    out['prec@R'] = float(np.mean(r <= len(r)))
    return out


def per_disease(S, ctx, label='strict', diseases=None):
    """Apply rank_metrics to every evaluated disease and return one row per disease.

    `S` is the full score matrix, one row per pool disease. `label` selects the positive set and the
    matching candidate mask: 'strict' is the primary definition used in the article, 'clean' and
    'tierA' are the stricter label variants used in the sensitivity analyses.
    """
    import context_base as C
    diseases = diseases or ctx['evald']; rows = []
    P = {'strict': ctx['pos'], 'clean': ctx['pos_clean'], 'tierA': ctx['pos_tierA']}[label]
    for d in diseases:
        j = ctx['did'][d]; m = C.cand_mask(ctx, d, label)
        mt = rank_metrics(S[j], m, P.get(d, []), np.random.default_rng(j))
        if mt: rows.append(dict(disease=d, **mt))
    return pd.DataFrame(rows)


def boot(vals, B=2000, seed=0):
    """Nonparametric bootstrap of the mean over diseases. Returns (mean, 2.5th, 97.5th percentile)."""
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_diff(a, b, B=2000, seed=0):
    """Paired disease-level bootstrap of mean(a - b).

    `a` and `b` hold the same metric for the same diseases in the same order, so resampling diseases
    keeps the pairing and removes the between-disease variance that dominates these metrics.

    Returns (difference, 2.5th percentile, 97.5th percentile, two-sided bootstrap p value). The p
    value is twice the smaller tail mass on either side of zero, capped at 1.
    """
    d = np.asarray(a, float) - np.asarray(b, float); rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(min(p, 1.0))


# ------------------------------------------------------------ druggability-stratified AUROC
def glob_strata(ctx):
    """Assign every protein to a stratum of the clinical prior.

    Stratum 0 holds the proteins with no prior clinical development at all, which is the majority,
    and the remainder are split into deciles of the prior count. Comparing models within a stratum
    asks whether a model discriminates among proteins of equal general druggability.
    """
    c = ctx['glob_cnt']; s = np.zeros(len(c), int); nz = c > 0
    q = pd.qcut(c[nz], 10, labels=False, duplicates='drop'); s[nz] = q + 1
    return s


def strat_cells(score, mask, pos, strata, rng):
    """AUROC within each prior stratum for one disease.

    Only cells that contain at least one positive and at least one negative are informative, and the
    rest are skipped. Returns a list of (stratum, number of positives, AUROC).
    """
    pos = np.asarray([p for p in pos if mask[p]], int); out = []
    if len(pos) == 0: return out
    ispos = np.zeros(len(mask), bool); ispos[pos] = True
    for k in np.unique(strata[pos]):
        cell = np.where(mask & (strata == k))[0]; y = ispos[cell]
        if y.sum() == 0 or (~y).sum() == 0: continue
        s = score[cell] + 1e-9 * rng.random(len(cell)) * (np.abs(score[cell]).max() + 1)
        rk = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
        out.append((int(k), int(n1), float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))))
    return out


def strat_auroc(S, ctx, label='strict', strata=None):
    """Prior-stratified AUROC, per disease and pooled.

    Within each disease the per-stratum AUROCs are averaged weighted by the number of positives in
    the stratum, and a disease with no informative cell is NaN. The pooled value weights every cell
    of every disease by its positive count.

    Returns (per-disease Series, pooled AUROC, total positives contributing).
    """
    import context_base as C
    strata = glob_strata(ctx) if strata is None else strata
    P = {'strict': ctx['pos'], 'clean': ctx['pos_clean']}[label]; per = {}; allc = []
    for d in ctx['evald']:
        j = ctx['did'][d]; cells = strat_cells(S[j], C.cand_mask(ctx, d, label), P.get(d, []), strata, np.random.default_rng(j))
        allc += cells
        per[d] = np.average([a for _, _, a in cells], weights=[w for _, w, _ in cells]) if cells else np.nan
    pooled = np.average([a for _, _, a in allc], weights=[w for _, w, _ in allc]) if allc else np.nan
    return pd.Series(per), float(pooled), int(sum(w for _, w, _ in allc))


# ------------------------------------------------------------ specificity
def donor_auprc(S, ctx, label='strict'):
    """Score every evaluated disease with every other disease's score row.

    Returns (list of evaluated diseases, matrix M) where M[i, e] is the AUPRC obtained when the
    positives and candidate mask of evaluated disease i are ranked by the scores the model produced
    for pool disease e. The diagonal entry, e equal to the disease's own row, is its actual AUPRC.
    A model whose ranking did not depend on the disease would give a flat row.
    """
    import context_base as C
    P = {'strict': ctx['pos'], 'clean': ctx['pos_clean']}[label]
    ev = [d for d in ctx['evald'] if len([p for p in P.get(d, []) if C.cand_mask(ctx, d, label)[p]])]
    M = np.full((len(ev), len(ctx['pool'])), np.nan)
    for i, d in enumerate(ev):
        m = C.cand_mask(ctx, d, label); pos = P[d]; rng = np.random.default_rng(i)
        for e in range(len(ctx['pool'])):
            M[i, e] = rank_metrics(S[e], m, pos, rng)['auprc']
    return ev, M


def permutation_test(ev, M, ctx, R=10000, seed=0):
    """Disease permutation test on the donor matrix from donor_auprc.

    Each evaluated disease is reassigned the score row of a uniformly chosen different pool disease,
    R times, and the macro AUPRC of each permutation is compared with the actual macro AUPRC. Two
    outlier-robust summaries are reported alongside it, the mean percentile of the actual value
    among its own donors and a sign test against the median donor, because a single disease with an
    extreme AUPRC can otherwise dominate the macro average.

    Returns (dict of statistics, per-disease excess over the expected donor value).
    """
    own = np.array([ctx['did'][d] for d in ev]); act = M[np.arange(len(ev)), own]
    rng = np.random.default_rng(seed); nP = M.shape[1]
    don = rng.integers(0, nP - 1, (R, len(ev))); don = don + (don >= own[None, :])      # uniform over other pool diseases
    perm = M[np.arange(len(ev))[None, :], don].mean(1)
    exp_perm = np.array([(M[i].sum() - M[i, own[i]]) / (nP - 1) for i in range(len(ev))])
 # rank-based (outlier-robust): per-disease percentile of actual among donors (ties 0.5); sign test of > median donor
    from scipy.stats import binomtest
    pct = np.array([((np.delete(M[i], own[i]) < act[i]).sum() + 0.5 * (np.delete(M[i], own[i]) == act[i]).sum()) / (nP - 1) for i in range(len(ev))])
    gt = np.array([act[i] > np.median(np.delete(M[i], own[i])) for i in range(len(ev))])
    return dict(mean_percentile=float(pct.mean()), sign_p=float(binomtest(int(gt.sum()), len(ev), 0.5).pvalue),
                actual_macro=float(act.mean()), perm_macro_mean=float(perm.mean()),
                drop=float(act.mean() - perm.mean()), drop_rel=float((act.mean() - perm.mean()) / max(act.mean(), 1e-12)),
                p=float((1 + (perm >= act.mean()).sum()) / (R + 1)),
                frac_dis_actual_gt_median_donor=float(np.mean([act[i] > np.median(np.delete(M[i], own[i])) for i in range(len(ev))]))), act - exp_perm


def cross_disease(S, ctx, topk=100):
    """How much the ranking actually differs between diseases.

    Returns the mean Spearman correlation between the full score rankings of pairs of evaluated
    diseases, the mean Jaccard overlap of their top-k candidate sets, and the fraction of the total
    rank variance explained by a protein main effect that is shared by every disease. A model that
    returned one global ranking would give a correlation near one and a variance fraction near one.
    """
    import context_base as C
    ev = ctx['evald']; rows = np.array([ctx['did'][d] for d in ev])
    X = np.vstack([rankdata(S[j]) for j in rows])          # rank over all genes
    rho = np.corrcoef(X); iu = np.triu_indices(len(ev), 1)
    tops = []
    for d, j in zip(ev, rows):
        m = C.cand_mask(ctx, d); cand = np.where(m)[0]
        r = _ranks(S[j][cand].astype(np.float64), np.random.default_rng(j)); tops.append(set(cand[r <= topk]))
    jac = [len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a, b in zip(*iu)]
    Xc = X - X.mean(); ss_tot = (Xc ** 2).sum(); ss_p = len(ev) * ((X.mean(0) - X.mean()) ** 2).sum()
    return dict(spearman_mean=float(np.nanmean(rho[iu])), jaccard_top100_mean=float(np.mean(jac)),
                var_frac_protein=float(ss_p / ss_tot))
