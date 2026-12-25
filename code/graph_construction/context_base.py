"""
Loads a window context and provides the candidate and training masks shared by all models. The
candidate mask excludes seed proteins, previously established clinical targets of the disease and its
ontological relatives, and later associations that do not satisfy the strict-new definition.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import os, sys, pickle, time, collections
import numpy as np, pandas as pd, scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import data_paths as dp

WINDOW = os.environ.get('NEURO_WINDOW', 'val')
OUT = f"{os.environ.get('DKG_WORK', ROOT + '/work')}/{WINDOW}/base" + os.environ.get('NEURO_OUT_TAG', '')   # tag: dry runs never overwrite
SEED_MIN = 0.1


def guard(window):
    """Refuse to open the 2023 test window unless it is requested deliberately.

    The test window was opened once, after the model and the decision criteria were frozen. This
    assertion exists so that no later script can touch it by accident, which would silently turn
    the held-out evaluation into a development set.
    """
    if window != 'val':
        ok = os.environ.get('NEURO_ALLOW_TEST') == '1'
        assert ok, 'the 2023 test window is opened only after the model is frozen; set NEURO_ALLOW_TEST=1 deliberately'


guard(WINDOW)
INPUT_REL = {'val': '21.06', 'test': '23.06', 'wm1': '19.06', 'wm2': '17.06'}[WINDOW]   # Open Targets release at the input date
B = lambda part: dp.bundle(WINDOW, part)


# ------------------------------------------------------------------ graph
def rwr_batch(P, S0, alpha=0.5, it=40):
    """P: column-stochastic (n x n) csr; S0: (n x B) restart distributions (columns sum to 1 or 0)."""
    X = S0.copy()
    for _ in range(it): X = alpha * S0 + (1 - alpha) * (P @ X)
    return X


def build():
    """Build the base context shared by every window: graph, ontologies, seeds and label sets.

    Assembles the protein-protein interaction matrix and its random-walk transition matrix, the GO
    term set and hierarchy restricted to biological process and molecular function, the Reactome
    membership matrix, the disease-associated seed proteins with their evidence scores, and the
    positive, excluded and ambiguous sets per disease. The result is pickled so that the window
    scripts and the model load it rather than rebuild it.
    """
    t = time.time(); os.makedirs(OUT, exist_ok=True)
    genes = B('genes').ENSG.tolist(); idx = {g: i for i, g in enumerate(genes)}; n = len(genes)
    e = B('ppi_combined700'); e = e[e.ENSG1.isin(idx) & e.ENSG2.isin(idx)]
    r, c, w = e.ENSG1.map(idx).values, e.ENSG2.map(idx).values, e.combined_score.values / 1000.
    A = sp.csr_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n))
    Ab = A.copy(); Ab.data[:] = 1
    deg = np.asarray(Ab.sum(1)).ravel(); ws = np.asarray(A.sum(1)).ravel()
    P = (A @ sp.diags(1 / np.maximum(ws, 1e-12))).tocsr()      # column-stochastic

 # ---- GO (biological process and molecular function, non-obsolete terms only)
    gt = B('go_terms'); gt = gt[(gt.obsolete == 0) & gt.namespace.isin(['biological_process', 'molecular_function'])]
    terms = sorted(gt.id); tid = {x: i for i, x in enumerate(terms)}; ns = dict(zip(gt.id, gt.namespace))
    ge = B('go_edges'); ge = ge[ge.child.isin(tid) & ge.parent.isin(tid)]
    def lists(rel):
        """Parent lists per term for one hierarchy relation, indexed by term position."""
        L = [[] for _ in terms]
        for a, b in zip(ge.child[ge.rel == rel], ge.parent[ge.rel == rel]): L[tid[a]].append(tid[b])
        return L
    isa, part = lists('is_a'), lists('part_of')
    reg = [[(tid[a], tid[b]) for a, b in zip(ge.child[ge.rel == rl], ge.parent[ge.rel == rl])]
           for rl in ('regulates', 'positively_regulates', 'negatively_regulates')]
    ga = B('go_annot_gaf'); ga = ga[~ga.qualifier.fillna('').str.contains('NOT') & ga.go.isin(tid) & ga.ENSG.isin(idx)]
    ga = ga[['ENSG', 'go']].drop_duplicates()
    Xd = sp.csr_matrix((np.ones(len(ga), np.float32), (ga.ENSG.map(idx).values, ga.go.map(tid).values)), shape=(n, len(terms)))
    st = dict(n=n, nodes=genes, idx=idx, A=A, terms=terms, tid=tid, isBP=np.array([ns[x] == 'biological_process' for x in terms]),
              Xd={'all': Xd}, par_cl=[sorted(set(a) | set(b)) for a, b in zip(isa, part)], isa=isa, part=part, reg=reg)

 # ---- Reactome (lowest level + ancestors)
    rm = B('reactome_members'); rm = rm[rm.ENSG.isin(idx)]
    rh = B('reactome_hierarchy'); par = collections.defaultdict(set)
    for a, b in zip(rh.parent, rh.child): par[b].add(a)
    def anc(x, seen=None):
        """All ancestors of a term, by iterative traversal of the parent lists."""
        out = set(); st_ = [x]
        while st_:
            y = st_.pop()
            for q in par.get(y, ()):
                if q not in out: out.add(q); st_.append(q)
        return out
    rows = set()
    for g, pw in zip(rm.ENSG, rm.pathwayId):
        rows.add((g, pw))
        for q in anc(pw): rows.add((g, q))
    pws = sorted({p for _, p in rows}); pid = {p: i for i, p in enumerate(pws)}
    rr = np.array([(idx[g], pid[p]) for g, p in rows])
    R = sp.csr_matrix((np.ones(len(rr), np.float32), (rr[:, 0], rr[:, 1])), shape=(n, len(pws)))

 # ---- tractability (OT 21.06 targets): summed category scores per modality
    tg = dp._pq(f'{dp.DATA}/ot_{INPUT_REL}/targets', ['id', 'tractability'])
    sm = np.zeros(n, np.float32); ab = np.zeros(n, np.float32); smcp = np.zeros(n, np.float32)
    for g, tr in zip(tg.id, tg.tractability):
        if g not in idx or tr is None: continue
        i = idx[g]
        for mod, arr in (('smallmolecule', sm), ('antibody', ab)):
            m = tr.get(mod) if isinstance(tr, dict) else None
            if m and m.get('categories'):
                cats = {k: v for k, v in m['categories'].items() if v is not None}
                arr[i] = float(sum(cats.values()))
                if mod == 'smallmolecule': smcp[i] = float(cats.get('clinical_precedence', 0) or 0)

 # ---- diseases
    D = B('diseases')
    pool = D[D.neuro & D.eligible_train].disease_2609.tolist()
    evald = D[D.neuro & D.eligible_train & D.eligible_eval].disease_2609.tolist()
    did = {d: i for i, d in enumerate(pool)}
    meta = D.set_index('disease_2609').loc[pool, ['name', 'core', 'n_train_ph2p', 'n_strict_pos', 'n_strict_pos_clean', 'n_strict_pos_tierA']]

    def by_d(df, col='targetId', dcol='disease_2609', keep=None):
        """Group a disease-target table into {disease: sorted array of protein indices}.

        Rows whose disease is outside the pool or whose target is outside the graph are dropped,
        and every disease in the pool gets an entry, empty if it has no rows.
        """
        df = df[df[dcol].isin(did) & df[col].isin(idx)]
        out = {d: np.array([], int) for d in pool}
        for d, g in df.groupby(dcol)[col]: out[d] = np.array(sorted({idx[x] for x in g}), int)
        return out
    sd = dp.seeds(WINDOW, 'nodrug_nolit', SEED_MIN); sd = sd[sd.disease_2609.isin(did) & sd.targetId.isin(idx)]
    seeds = by_d(sd)
    seed_score = {d: np.zeros(0) for d in pool}
    for d, g in sd.groupby('disease_2609'): seed_score[d] = g.set_index('targetId').score.reindex([genes[i] for i in seeds[d]]).values
    gen = dp.seeds(WINDOW, 'genetics', 0.0); gen = gen[gen.disease_2609.isin(did) & gen.targetId.isin(idx)]
    GEN = np.zeros((len(pool), n), np.float32)
    GEN[gen.disease_2609.map(did).values, gen.targetId.map(idx).values] = gen.score.values
    lab_tr = dp.train_labels(WINDOW)                     # input-time ph2+ (indication x MoA), all diseases
    lab_tr = lab_tr[lab_tr.targetId.isin(idx)]
    train_pos = by_d(lab_tr)
    excl = by_d(B('exclusion')); amb = by_d(B('ambiguous_t1_ph2p'))
    L = B('labels_strict'); L = L[L.disease_2609.isin(evald)]
    pos = by_d(L); pos_clean = by_d(L[L.clean]); pos_tierA = by_d(L[L.tierA])
 # global ph2+ counts (any disease, input time, ind x MoA, mapped d26) -> GLOB; any-source for tier-A candidate restriction
    glob_cnt = np.bincount(lab_tr.drop_duplicates().targetId.map(idx).values, minlength=n).astype(np.float32)
    n_glob_dis = lab_tr.disease_2609.nunique()
    icp = B('input_clinical_pairs'); icp = icp[(icp.rank_any >= 4) & icp.targetId.isin(idx)]
    clin_any = np.zeros(n, bool); clin_any[icp.targetId.map(idx).values] = True
    bip = lab_tr.drop_duplicates()[['disease_2609', 'targetId']]     # bipartite clinical network for XSwap

 # ---- OT overall (21.06, all sources incl. ChEMBL) mapped to 26.09 id (max over input ids)
    OTO = np.full((len(pool), n), 0, np.float32); oto_ok = False
    f = f'{dp.DATA}/ot_{INPUT_REL}/associationByOverallDirect'
    if os.path.exists(f'{dp.DATA}/_dl_status/ot2106_overall.done'):
        m = {}
        for d26, ids in zip(D.disease_2609, D.input_ids):
            if d26 in did and isinstance(ids, str):
                for x in ids.split(';'): m.setdefault(x, []).append(d26)
        o = dp._pq(f, ['diseaseId', 'targetId', 'score']); o = o[o.diseaseId.isin(m) & o.targetId.isin(idx)]
        o = o.assign(d26=o.diseaseId.map(m)).explode('d26').groupby(['d26', 'targetId'], as_index=False).score.max()
        OTO[o.d26.map(did).values, o.targetId.map(idx).values] = o.score.values; oto_ok = True
 # OT-style harmonic sum over NON-drug sources incl. literature (OT 21.06 default weights), as leakage-safe variant
    W21 = dict(europepmc=0.2, expression_atlas=0.2, phenodigm=0.2, progeny=0.5, slapenrich=0.5, sysbio=0.5, crispr=0.5)
    s = B('seeds_long'); s = s[s.d26.isin(did) & s.targetId.isin(idx)]
    s = s.groupby(['d26', 'targetId', 'datasourceId'], as_index=False).score.max()
    s['w'] = s.score * s.datasourceId.map(W21).fillna(1.0)
    s = s.sort_values(['d26', 'targetId', 'w'], ascending=[True, True, False])
    s['k'] = s.groupby(['d26', 'targetId']).cumcount() + 1; s['h'] = s.w / s.k ** 2
    hs = s.groupby(['d26', 'targetId'], as_index=False).h.sum(); hs['h'] = (hs.h / (np.pi ** 2 / 6)).clip(0, 1)
    OTN = np.zeros((len(pool), n), np.float32); OTN[hs.d26.map(did).values, hs.targetId.map(idx).values] = hs.h.values

    ctx = dict(window=WINDOW, genes=genes, idx=idx, n=n, A=A, Ab=Ab, P=P, deg=deg, st=st, R=R, pws=pws,
               sm=sm, ab=ab, smcp=smcp, pool=pool, evald=evald, did=did, meta=meta, seeds=seeds, seed_score=seed_score,
               GEN=GEN, train_pos=train_pos, excl=excl, amb=amb, pos=pos, pos_clean=pos_clean, pos_tierA=pos_tierA,
               glob_cnt=glob_cnt, n_glob_dis=n_glob_dis, clin_any=clin_any, bip=bip, OTO=OTO, oto_ok=oto_ok, OTN=OTN)
    pickle.dump(ctx, open(f'{OUT}/ctx.pkl', 'wb'), protocol=4)
    print('ctx built %.0fs n=%d pool=%d eval=%d terms=%d pathways=%d oto=%s' % (time.time() - t, n, len(pool), len(evald), len(terms), len(pws), oto_ok), flush=True)
    return ctx


def load():
    """Load the pickled base context built by build()."""
    return pickle.load(open(f'{OUT}/ctx.pkl', 'rb'))


# ------------------------------------------------------------------ masks
def cand_mask(ctx, d, label='strict'):
    """Candidates = genes - seeds - input-time ph2+ of d & relatives (exclusion) - ambiguous T1 ph2+ (A2).
    label='clean': non-clean strict positives also removed (they are neither clean positives nor negatives)."""
    m = np.ones(ctx['n'], bool)
    for k in ('seeds', 'excl', 'amb'): m[ctx[k][d]] = False
    if label == 'clean': m[np.setdiff1d(ctx['pos'].get(d, []), ctx['pos_clean'].get(d, []))] = False
    if label == 'tierA': m &= ~ctx['clin_any']; m[ctx['pos_tierA'].get(d, [])] = True
    return m


def train_mask(ctx, d):
    """Training rows for disease d: genes - seeds - ambiguous; label = input-time ph2+ of d (relatives' ph2+ removed)."""
    m = np.ones(ctx['n'], bool); m[ctx['seeds'][d]] = False; m[ctx['amb'][d]] = False
    rel = np.setdiff1d(ctx['excl'][d], ctx['train_pos'][d]); m[rel] = False
    return m


# ------------------------------------------------------------------ ontology profile helpers
def _idf_rows(X, n):
    """Inverse-document-frequency weighting of an annotation matrix, with the row norms.

    Terms annotating fewer than 5 or more than 1000 proteins are dropped, because a term that
    almost nothing or almost everything carries cannot separate proteins. The remaining columns are
    weighted by log(n / term size), so a specific term counts for more than a generic one.

    Returns (weighted matrix, row norms) ready for cosine similarity.
    """
    size = np.asarray(X.sum(0)).ravel(); ok = (size >= 5) & (size <= 1000)
    idf = np.log(n / np.maximum(size, 1)); Xo = X[:, np.where(ok)[0]].multiply(idf[ok]).tocsr()
    return Xo, np.sqrt(np.asarray(Xo.multiply(Xo).sum(1)).ravel()) + 1e-9


def _prof_sim(Xo, nrm, S):
    """Cosine similarity of every protein to the mean annotation profile of the seed set S.

    This is the 'how much does this protein look like the known biology of this disease' feature.
    A disease with no seeds gets all zeros rather than an undefined profile.
    """
    if len(S) == 0: return np.zeros(Xo.shape[0], np.float32)
    prof = np.asarray(Xo[S].mean(0)).ravel(); return ((Xo @ prof) / nrm / (np.linalg.norm(prof) + 1e-9)).astype(np.float32)


if __name__ == '__main__':
    build()
