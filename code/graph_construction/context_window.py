"""
Window-level context loader used by the model and the evaluation scripts. Selects the input date
from the NEURO_WINDOW environment variable and exposes the graph, features, seeds, labels and the
list of evaluated diseases.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import os, sys, pickle, time, collections
import numpy as np, pandas as pd, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import data_paths as dp
import context_base as C3

WINDOW = os.environ.get('NEURO_WINDOW', 'val'); C3.guard(WINDOW)
OUT = f"{os.environ.get('DKG_WORK', ROOT + '/work')}/{WINDOW}/window" + os.environ.get('NEURO_OUT_TAG', '')
SEED_MIN = 0.1
B = lambda part: dp.bundle(WINDOW, part)
GROUPS = collections.OrderedDict(
    lit=['europepmc'], animal=['phenodigm'], gwas=['ot_genetics_portal'], expr=['expression_atlas'], phewas=['phewas_catalog'],
    somatic=['cancer_gene_census', 'intogen', 'eva_somatic'], pathway=['slapenrich', 'progeny', 'sysbio', 'crispr'],
    eva=['eva'], rare=['genomics_england', 'orphanet', 'uniprot_variants', 'uniprot_literature', 'gene2phenotype', 'clingen'],
    reactome=['reactome'])
FEAT_X = [f'src_{k}' for k in GROUPS] + ['otn_lit', 'otn_nolit', 'seed', 'seed_score', 'rwr_log', 'go_sim', 'rx_sim',
                                        'n_seed_nb', 'frac_seed_nb', 'w_seed_nb', 'gen_direct', 'gen_rwr_log']
LIT_FEATS = ['src_lit', 'otn_lit']           # removed in the 'nolit' variant
FEAT_P = ['log_deg', 'go_breadth', 'log_n_rx', 'tract_sm', 'tract_ab']


def build():
    """Build the per-window context: feature tensor, labels, masks and the clinical prior.

    Everything here is restricted to what was known at the input date of the window. The feature
    tensor X has shape (diseases, proteins, 22) and holds the disease-specific protein features,
    FP holds the 5 generic protein features, and the clinical prior counts development in other
    diseases. The result is pickled and loaded by the model and the evaluation code.
    """
    t = time.time(); os.makedirs(OUT, exist_ok=True)
    c3 = C3.load(); n = c3['n']; idx = c3['idx']; genes = c3['genes']
    D = B('diseases')
    pool = D[D.eligible_train].disease_2609.tolist(); did = {d: i for i, d in enumerate(pool)}
    evald = D[D.eligible_train & D.eligible_eval].disease_2609.tolist()
    neuro = set(D[D.neuro].disease_2609)
    evald_neuro = [d for d in evald if d in neuro]
    assert set(evald_neuro) == set(c3['evald']), 'neurological evaluation set differs from the base context'
    meta = D.set_index('disease_2609').loc[pool, ['name', 'neuro', 'core', 'n_train_ph2p', 'n_strict_pos', 'n_strict_pos_clean']]

    def by_d(df, col='targetId', dcol='disease_2609'):
        """Group a disease-target table into {disease: sorted array of protein indices}."""
        df = df[df[dcol].isin(did) & df[col].isin(idx)]
        out = {d: np.array([], int) for d in pool}
        for d, g in df.groupby(dcol)[col]: out[d] = np.array(sorted({idx[x] for x in g}), int)
        return out
    sd = dp.seeds(WINDOW, 'nodrug_nolit', SEED_MIN); sd = sd[sd.disease_2609.isin(did) & sd.targetId.isin(idx)]
    seeds = by_d(sd)
    lab_tr = dp.train_labels(WINDOW); lab_tr = lab_tr[lab_tr.targetId.isin(idx)].drop_duplicates()
    train_pos = by_d(lab_tr)
    excl = by_d(B('exclusion')); amb = by_d(B('ambiguous_t1_ph2p'))
    L = B('labels_strict'); L = L[L.disease_2609.isin(evald)]
    pos = by_d(L); pos_clean = by_d(L[L.clean]); pos_tierA = by_d(L[L.tierA])
    icp = B('input_clinical_pairs'); icp = icp[(icp.rank_any >= 4) & icp.targetId.isin(idx)]
    clin_any = np.zeros(n, bool); clin_any[icp.targetId.map(idx).values] = True
    glob_cnt = np.bincount(lab_tr.targetId.map(idx).values, minlength=n).astype(np.float32)
    assert np.allclose(glob_cnt, c3['glob_cnt'])
    n_glob_dis = lab_tr.disease_2609.nunique()

 # ---- relatives (26.09 ancestors/descendants) among diseases with input-time ph2+ -> leave-relatives-out g
    d26 = pd.read_parquet(f'{dp.DATA}/ot_26.09/disease', columns=['id', 'ancestors', 'descendants'])
    Lst = lambda x: list(x) if x is not None else []
    rel = {i: set(Lst(a)) | set(Lst(dd)) for i, a, dd in zip(d26.id, d26.ancestors, d26.descendants)}
    labd = sorted(lab_tr.disease_2609.unique()); lid = {d: i for i, d in enumerate(labd)}
    Mlab = sp.csr_matrix((np.ones(len(lab_tr), np.float32), (lab_tr.disease_2609.map(lid).values, lab_tr.targetId.map(idx).values)),
                         shape=(len(labd), n))
    Mlab.data[:] = 1
    G_LRO = np.zeros((len(pool), n), np.float32); nrel = np.zeros(len(pool), int)
    for j, d in enumerate(pool):
        rr = [lid[x] for x in (rel.get(d, set()) | {d}) if x in lid]; nrel[j] = len(rr)
        sub = np.asarray(Mlab[rr].sum(0)).ravel() if rr else 0
        G_LRO[j] = (glob_cnt - sub) / (n_glob_dis - len(rr))

 # ---- per-source features (input time, non-drug)
    s = B('seeds_long'); s = s[s.d26.isin(did) & s.targetId.isin(idx)]
    g2k = {src: k for k, v in GROUPS.items() for src in v}
    s = s.assign(grp=s.datasourceId.map(g2k)); s = s[s.grp.notna()]
    nX = len(FEAT_X); X = np.zeros((len(pool), n, nX), np.float16)
    gm = s.groupby(['d26', 'targetId', 'grp'], as_index=False).score.max()
    for k_i, k in enumerate(GROUPS):
        q = gm[gm.grp == k]; X[q.d26.map(did).values, q.targetId.map(idx).values, k_i] = q.score.values
    W21 = dict(europepmc=0.2, expression_atlas=0.2, phenodigm=0.2, progeny=0.5, slapenrich=0.5, sysbio=0.5, crispr=0.5)
    def harm(df):
        """Combine the evidence scores of one disease-target pair into a single value.

        Each data source contributes its best score, weighted by the source weight. The weighted
        scores are then sorted and combined harmonically, dividing the k-th largest by k squared
        and normalising by the sum of that series, so that one strong source dominates while
        several weaker ones still add. This reproduces the Open Targets association scoring.
        """
        df = df.groupby(['d26', 'targetId', 'datasourceId'], as_index=False).score.max()
        df['w'] = df.score * df.datasourceId.map(W21).fillna(1.0)
        df = df.sort_values(['d26', 'targetId', 'w'], ascending=[True, True, False])
        df['k'] = df.groupby(['d26', 'targetId']).cumcount() + 1; df['h'] = df.w / df.k ** 2
        hs = df.groupby(['d26', 'targetId'], as_index=False).h.sum(); hs['h'] = (hs.h / (np.pi ** 2 / 6)).clip(0, 1); return hs
    full = B('seeds_long'); full = full[full.d26.isin(did) & full.targetId.isin(idx)]
    for col, df in (('otn_lit', full), ('otn_nolit', full[full.lit == 0])):
        hs = harm(df); X[hs.d26.map(did).values, hs.targetId.map(idx).values, FEAT_X.index(col)] = hs.h.values
    print('source feats %.0fs' % (time.time() - t), flush=True)

 # ---- seed propagation features
    on_Xd = c3['st']['Xd']['all']
    Xo, nrm = C3._idf_rows(on_Xd.tocsr(), n); Ro, rnrm = C3._idf_rows(c3['R'], n)
    gen = dp.seeds(WINDOW, 'genetics', 0.0); gen = gen[gen.disease_2609.isin(did) & gen.targetId.isin(idx)]
    GEN = np.zeros((len(pool), n), np.float32); GEN[gen.disease_2609.map(did).values, gen.targetId.map(idx).values] = gen.score.values
    Bn = len(pool); S0 = np.zeros((n, Bn), np.float32); G0 = np.zeros((n, Bn), np.float32)
    seed_score = {}
    for j, d in enumerate(pool):
        S = seeds[d]
        if len(S): S0[S, j] = 1 / len(S)
        g = np.where(GEN[j] > SEED_MIN)[0]
        if len(g): G0[g, j] = 1 / len(g)
    RW = C3.rwr_batch(c3['P'], S0).T; RG = C3.rwr_batch(c3['P'], G0).T
    print('rwr %.0fs' % (time.time() - t), flush=True)
    sdi = sd.set_index(['disease_2609', 'targetId']).score
    Ab, A = c3['Ab'], c3['A']; deg = c3['deg']
    for j, d in enumerate(pool):
        S = seeds[d]; sv = np.zeros(n, np.float32); sv[S] = 1
        X[j, :, FEAT_X.index('seed')] = sv
        nb = Ab @ sv
        X[j, :, FEAT_X.index('rwr_log')] = np.log(RW[j] + 1e-12)
        X[j, :, FEAT_X.index('go_sim')] = C3._prof_sim(Xo, nrm, S); X[j, :, FEAT_X.index('rx_sim')] = C3._prof_sim(Ro, rnrm, S)
        X[j, :, FEAT_X.index('n_seed_nb')] = np.log1p(nb); X[j, :, FEAT_X.index('frac_seed_nb')] = nb / np.maximum(deg, 1)
        X[j, :, FEAT_X.index('w_seed_nb')] = np.log1p(A @ sv)
        X[j, :, FEAT_X.index('gen_direct')] = GEN[j]; X[j, :, FEAT_X.index('gen_rwr_log')] = np.log(RG[j] + 1e-12)
    q = sd; X[q.disease_2609.map(did).values, q.targetId.map(idx).values, FEAT_X.index('seed_score')] = q.score.values
    for d in pool: seed_score[d] = sd[sd.disease_2609 == d].set_index('targetId').score.reindex([genes[i] for i in seeds[d]]).values if len(seeds[d]) else np.zeros(0)
    FP = np.stack([np.log1p(deg), np.log1p(np.asarray(on_Xd.sum(1)).ravel()), np.log1p(np.asarray(c3['R'].sum(1)).ravel()),
                   c3['sm'], c3['ab']], 1).astype(np.float32)
    assert np.isfinite(X.astype(np.float32)).all()
    np.save(f'{OUT}/X.npy', X); np.save(f'{OUT}/FP.npy', FP); np.save(f'{OUT}/G_LRO.npy', G_LRO)
    ctx = dict(window=WINDOW, genes=genes, idx=idx, n=n, A=c3['A'], Ab=Ab, P=c3['P'], deg=deg, st=c3['st'], R=c3['R'], pws=c3['pws'],
               sm=c3['sm'], ab=c3['ab'], pool=pool, evald=evald, evald_neuro=evald_neuro, did=did, meta=meta, seeds=seeds,
               seed_score=seed_score, train_pos=train_pos, excl=excl, amb=amb, pos=pos, pos_clean=pos_clean, pos_tierA=pos_tierA,
               glob_cnt=glob_cnt, n_glob_dis=n_glob_dis, clin_any=clin_any, nrel=nrel, feat_x=FEAT_X, feat_p=FEAT_P)
    pickle.dump(ctx, open(f'{OUT}/ctx.pkl', 'wb'), protocol=4)
    st = dict(n=n, pool=len(pool), evald=len(evald), evald_neuro=len(evald_neuro), n_pos_all=int(sum(len(v) for v in pos.values())),
              n_pos_neuro=int(sum(len(pos[d]) for d in evald_neuro)), median_relatives=float(np.median(nrel)),
              secs=round(time.time() - t))
    import json; json.dump(st, open(f'{OUT}/ctx_stats.json', 'w'), indent=1); print(st, flush=True)
    return ctx


def load():
    """Load the pickled window context built by build()."""
    return pickle.load(open(f'{OUT}/ctx.pkl', 'rb'))


def neuro_view(ctx):
    """shallow copy whose evald = neuro eval diseases (eval.py functions iterate ctx['evald'])."""
    c = dict(ctx); c['evald'] = ctx['evald_neuro']; return c


if __name__ == '__main__':
    build()
