"""
The proposed model. The prioritization score is s(d,p) = a g(p|d) + h(d,p), where g is the frozen
clinical prior, a is a scalar fitted once with h set to zero and then frozen, and h is the
disease-conditioned residual. The residual is produced by a relation-gated R-GCN over the biological
graph, conditioned on a disease context representation built from seed-weighted ontology profiles,
and a prediction head that also receives the original protein features and the disease context
directly. Training uses a sampled listwise ranking loss with an auxiliary objective on established
clinical targets.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import os, sys, time, json, argparse
import numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.join(os.environ.get('DKG_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), 'code', 'graph_construction'); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import context_window as C, context_base as C3

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--seeds', default='0')
ap.add_argument('--hid', type=int, default=32); ap.add_argument('--layers', type=int, default=2)
ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--drop', type=float, default=0.1); ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--nneg', type=int, default=1000)
ap.add_argument('--cond', default='gate', choices=['gate', 'none'], help="'gate' is the proposed disease-conditioned relation gating; 'none' is the ungated ablation")
ap.add_argument('--nograph', action='store_true', help='remove message passing (node features are left unchanged)')
ap.add_argument('--drop_rel', default='', help="comma-separated relation groups to remove: ppi, go, rx")
ap.add_argument('--rewire', type=int, default=-1, help='seed for degree-preserving edge rewiring (-1 = off)')
ap.add_argument('--relshuf', type=int, default=-1, help='seed for relation-type shuffling (-1 = off)')
ap.add_argument('--save_h', action='store_true', help='also store the residual h(d,p) alongside the score')
ap.add_argument('--nodis', action='store_true', help='disease-independent residual: zero all disease-specific protein features and the disease descriptor, so h depends on the protein and the graph only')
ap.add_argument('--nohier', action='store_true', help='remove only the four ontology hierarchy relations (GO and Reactome child<->parent); annotation edges and all node features are kept')
ap.add_argument('--tm', action='store_true', help='train on time-matched labels, that is, targets that entered clinical development before the input date rather than the full label set')
ap.add_argument('--tm_aux', type=float, default=0.0, help='weight of auxiliary all-label ranking loss when --tm')
ap.add_argument('--tm_tag', default='', help="TM label file suffix ('' = 5y default, '3y', '8y')")
ap.add_argument('--noamb', action='store_true', help='training masks without ambiguous-label removal (used by the reported model)')
args = ap.parse_args()
dev = torch.device('cuda')
ctx = C.load(); n = ctx['n']; pool = ctx['pool']; NB = len(pool); FX = list(ctx['feat_x'])
SCROOT = os.environ['SCROOT']; TMDIR = os.environ.get('TMDIR', C.OUT); TMVAR = os.environ.get('TMVAR', '')
OUTD = f'{SCROOT}/scores/{args.name}'; os.makedirs(OUTD, exist_ok=True)
DROPS = set(x for x in args.drop_rel.split(',') if x)
FEAT_OF = dict(ppi=['rwr_log', 'n_seed_nb', 'frac_seed_nb', 'w_seed_nb', 'gen_rwr_log'], go=['go_sim'], rx=['rx_sim', 'src_reactome'])


# ------------------------------------------------------------------ graph pieces (possibly rewired / shuffled)
def swap_bip(r, c, ncol, rng, mult=3):
    """Degree-preserving double-edge swap on a bipartite edge list, used by --rewire.

    Repeatedly picks two edges (ri, ci) and (rj, cj) and rewires them to (ri, cj) and (rj, ci),
    which leaves the degree of every node on both sides unchanged. A swap is rejected if it would
    create a duplicate edge, so the result stays a simple graph. The randomised graph therefore has
    the same degree sequence as the real one and differs only in which nodes are connected, which is
    what makes it a control for graph structure rather than for degree.

    Returns (row indices, column indices, fraction of attempted swaps accepted).
    """
    r, c = r.copy(), c.copy(); E = len(r); key = set((r * ncol + c).tolist()); acc = 0
    I = rng.integers(0, E, mult * E); J = rng.integers(0, E, mult * E)
    for i, j in zip(I.tolist(), J.tolist()):
        ri, ci, rj, cj = r[i], c[i], r[j], c[j]
        if ri == rj or ci == cj: continue
        k1, k2 = ri * ncol + cj, rj * ncol + ci
        if k1 in key or k2 in key: continue
        key.discard(ri * ncol + ci); key.discard(rj * ncol + cj); key.add(k1); key.add(k2); c[i], c[j] = cj, ci; acc += 1
    return r, c, acc / E


def swap_undirected(u, v, nn_, rng, mult=3):
    """Degree-preserving double-edge swap on an undirected edge list, used by --rewire.

    The same procedure as swap_bip, but both endpoints come from one node set, so the swap is also
    attempted in the flipped orientation and any swap involving fewer than four distinct nodes is
    rejected. Returns (u, v, fraction of attempted swaps accepted).
    """
    u, v = u.copy(), v.copy(); E = len(u)
    key = set((np.minimum(u, v) * nn_ + np.maximum(u, v)).tolist()); acc = 0
    I = rng.integers(0, E, mult * E); J = rng.integers(0, E, mult * E); flip = rng.random(mult * E) < 0.5
    for i, j, fl in zip(I.tolist(), J.tolist(), flip.tolist()):
        a, b, c_, d = u[i], v[i], u[j], v[j]
        if fl: c_, d = d, c_
        if len({a, b, c_, d}) < 4: continue
        k1 = min(a, d) * nn_ + max(a, d); k2 = min(c_, b) * nn_ + max(c_, b)
        if k1 in key or k2 in key: continue
        key.discard(min(a, b) * nn_ + max(a, b)); key.discard(min(u[j], v[j]) * nn_ + max(u[j], v[j])); key.add(k1); key.add(k2)
        v[i] = d; u[j], v[j] = c_, b; acc += 1
    return u, v, acc / E


def graph_parts():
    """Load the three stored graph components, randomising them first if --rewire is set.

    Returns (A, Xd, R, info): A is the weighted symmetric protein-protein adjacency, Xd the binary
    protein-by-GO-term annotation matrix, R the binary protein-by-Reactome-pathway matrix, and info
    records the accepted-swap fraction of each randomisation.
    """
    A, Xd, R = ctx['A'].tocsr(), ctx['st']['Xd']['all'].tocsr(), ctx['R'].tocsr(); info = {}
    if args.rewire >= 0:
        rng = np.random.default_rng(1000 + args.rewire)
        a = sp.triu(A, 1).tocoo(); u, v, fa = swap_undirected(a.row, a.col, n, rng)
        A = sp.csr_matrix((np.r_[a.data, a.data], (np.r_[u, v], np.r_[v, u])), shape=A.shape)
        x = Xd.tocoo(); r_, c_, fx = swap_bip(x.row, x.col, Xd.shape[1], rng); Xd = sp.csr_matrix((np.ones(len(r_), np.float32), (r_, c_)), shape=Xd.shape)
        x = R.tocoo(); r_, c_, fr = swap_bip(x.row, x.col, R.shape[1], rng); R = sp.csr_matrix((np.ones(len(r_), np.float32), (r_, c_)), shape=R.shape)
        info.update(rewire_acc_ppi=fa, rewire_acc_go=fx, rewire_acc_rx=fr)
    return A, Xd, R, info


def recompute_graph_feats(X, A, Xd, R):
    """Recompute every graph-derived protein feature on a rewired graph, in place.

    The stored per-pair features include random-walk proximity to the seed proteins and ontology
    profile similarity to them. Those are functions of the graph, so leaving them untouched while
    rewiring the edges would let the model recover the real structure through the features and
    would make the randomisation control meaningless. This recomputes all of them from the graph
    passed in. `X` has shape (diseases, proteins, features) and is modified in place.
    """
    Ab = A.copy(); Ab.data[:] = 1; deg = np.asarray(Ab.sum(1)).ravel(); ws = np.asarray(A.sum(1)).ravel()
    P = (A @ sp.diags(1 / np.maximum(ws, 1e-12))).tocsr()
    Xo, nrm = C3._idf_rows(Xd, n); Ro, rnrm = C3._idf_rows(R, n)
    S0 = np.zeros((n, NB), np.float32); G0 = np.zeros((n, NB), np.float32)
    for j, d in enumerate(pool):
        S = ctx['seeds'][d]
        if len(S): S0[S, j] = 1 / len(S)
        g = np.where(X[j, :, FX.index('gen_direct')].astype(np.float32) > C.SEED_MIN)[0]
        if len(g): G0[g, j] = 1 / len(g)
    RW = C3.rwr_batch(P, S0).T; RG = C3.rwr_batch(P, G0).T
    for j, d in enumerate(pool):
        S = ctx['seeds'][d]; sv = np.zeros(n, np.float32); sv[S] = 1; nb = Ab @ sv
        X[j, :, FX.index('rwr_log')] = np.log(RW[j] + 1e-12); X[j, :, FX.index('gen_rwr_log')] = np.log(RG[j] + 1e-12)
        X[j, :, FX.index('go_sim')] = C3._prof_sim(Xo, nrm, S); X[j, :, FX.index('rx_sim')] = C3._prof_sim(Ro, rnrm, S)
        X[j, :, FX.index('n_seed_nb')] = np.log1p(nb); X[j, :, FX.index('frac_seed_nb')] = nb / np.maximum(deg, 1)
        X[j, :, FX.index('w_seed_nb')] = np.log1p(A @ sv)


def relation_mats(A, Xd, R, shuf_seed=None):
    """Build the row-normalised message-passing matrices, one per directed relation type.

    Nodes are stacked as [proteins | GO terms | Reactome pathways], giving N = n + T + NP. The
    stored graph holds five relations: weighted protein-protein interaction, protein-to-GO
    annotation, GO child-to-parent, protein-to-Reactome membership and Reactome child-to-parent.
    Each of the four non-symmetric relations is added in both directions here, which together with
    the symmetric interaction relation gives the nine directed relation types of the article.

    --drop_rel removes a whole relation group, --nohier removes only the four hierarchy relations
    while keeping the annotation edges, and --relshuf permutes the relation label of every edge
    while keeping the number of edges per relation, which preserves the graph but destroys the
    meaning of the relation types.

    Each matrix is normalised by in-degree, so a message-passing step averages over incoming
    neighbours instead of summing, which keeps high-degree hub proteins from dominating.

    Returns (list of sparse tensors on the device, relation names, N, info).
    """
    st = ctx['st']; T = Xd.shape[1]; NP = R.shape[1]; N = n + T + NP
    E = []                                                 # list of (name, src, dst, w)  message src -> dst
    a = A.tocoo(); E.append(('ppi', a.row, a.col, a.data.astype(np.float32)))
    x = Xd.tocoo(); E += [('prot>go', x.row, n + x.col, None), ('go>prot', n + x.col, x.row, None)]
    ch = np.array([(c, p) for c, ps in enumerate(st['par_cl']) for p in ps])
    E += [('go_c>p', n + ch[:, 0], n + ch[:, 1], None), ('go_p>c', n + ch[:, 1], n + ch[:, 0], None)]
    r = R.tocoo(); E += [('prot>rx', r.row, n + T + r.col, None), ('rx>prot', n + T + r.col, r.row, None)]
    import data_paths as dp
    rh = dp.bundle(C.WINDOW, 'reactome_hierarchy'); pid = {p: i for i, p in enumerate(ctx['pws'])}
    rh = rh[rh.parent.isin(pid) & rh.child.isin(pid)]
    pc = np.array([(pid[c], pid[p]) for p, c in zip(rh.parent, rh.child)])
    E += [('rx_c>p', n + T + pc[:, 0], n + T + pc[:, 1], None), ('rx_p>c', n + T + pc[:, 1], n + T + pc[:, 0], None)]
    grp = {'ppi': 'ppi', 'prot>go': 'go', 'go>prot': 'go', 'go_c>p': 'go', 'go_p>c': 'go',
           'prot>rx': 'rx', 'rx>prot': 'rx', 'rx_c>p': 'rx', 'rx_p>c': 'rx'}
    E = [e for e in E if grp[e[0]] not in DROPS]
    if args.nohier: E = [e for e in E if e[0] not in ('go_c>p', 'go_p>c', 'rx_c>p', 'rx_p>c')]
    E = [(nm, s, d_, np.ones(len(s), np.float32) if w is None else w) for nm, s, d_, w in E]
    info = {}
    if args.relshuf >= 0 or shuf_seed is not None:         # permute relation labels across all edges (counts per type kept)
        rng = np.random.default_rng(2000 + (args.relshuf if shuf_seed is None else shuf_seed))
        lab = np.concatenate([np.full(len(s), k) for k, (_, s, _, _) in enumerate(E)]); rng.shuffle(lab)
        S_ = np.concatenate([s for _, s, _, _ in E]); D_ = np.concatenate([d_ for _, _, d_, _ in E]); W_ = np.concatenate([w for *_, w in E])
        E = [(nm, S_[lab == k], D_[lab == k], W_[lab == k]) for k, (nm, *_) in enumerate(E)]
        info['relshuf'] = args.relshuf if shuf_seed is None else shuf_seed
    mats = []
    for nm, s, d_, w in E:
        M = sp.csr_matrix((w, (d_, s)), shape=(N, N)); dg = np.asarray(M.sum(1)).ravel()
        M = (sp.diags(1 / np.maximum(dg, 1e-9)) @ M).tocoo()
        mats.append(torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), (N, N)).coalesce().to(dev))
    return mats, [e[0] for e in E], N, info


def disease_desc(X, Xd, R):
    """Build the 108-dimensional disease descriptor used to condition the model.

    A disease is described by what its seed proteins are annotated with, not by its name, so that
    the descriptor is defined for any disease with at least one seed. The GO and Reactome
    annotation matrices are inverse-document-frequency weighted and reduced by truncated SVD to 64
    and 32 dimensions, each protein's row is unit-normalised, and the descriptor is the
    seed-score-weighted average of its seed proteins' rows. Two seed statistics are appended, the
    log seed count and a flag for having no seeds at all, together with the log count of proteins
    carrying evidence from each of the evidence sources. The result is standardised across
    diseases. This is the vector written as delta_d in the article, mapped to z_d by the model.
    """
    from sklearn.decomposition import TruncatedSVD
    Xo, _ = C3._idf_rows(Xd, n); Ro, _ = C3._idf_rows(R, n)
    U = [TruncatedSVD(k, random_state=0).fit_transform(M) for M, k in ((Xo, 64), (Ro, 32))]
    U = np.hstack([u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9) for u in U]).astype(np.float32)
    src = [FX.index(f'src_{k}') for k in C.GROUPS]
    Dd = np.zeros((NB, U.shape[1] + 2 + len(src)), np.float32)
    for j, d in enumerate(pool):
        S = ctx['seeds'][d]
        if len(S):
            w = np.asarray(ctx['seed_score'][d], np.float32); w = w / w.sum(); Dd[j, :U.shape[1]] = w @ U[S]
        Dd[j, U.shape[1]] = np.log1p(len(S)); Dd[j, U.shape[1] + 1] = float(len(S) == 0)
        Dd[j, U.shape[1] + 2:] = np.log1p((X[j][:, src] > 0).sum(0))
    return (Dd - Dd.mean(0)) / (Dd.std(0) + 1e-6)


# ------------------------------------------------------------------ model
class HNet(nn.Module):
    """The learned residual h(d, p).

    A relation-gated R-GCN over the heterogeneous graph produces a protein representation, and a
    prediction head maps the concatenation of that representation, the original protein features
    and the disease context to a scalar. Protein nodes enter the graph with their features through
    a linear layer, while GO and Reactome nodes have free embeddings, because they have no features
    of their own.

    Disease conditioning enters in two places: the relation gates alpha, which scale the
    contribution of each relation type at each layer, and the disease context vector z_d, which is
    concatenated into the prediction head. The gate layer is initialised to zero so that alpha
    starts at one for every relation, that is, training starts from the ungated model.
    """

    def __init__(s, N, nrel, fx, fp, fdesc):
        """N total nodes, nrel relation types, fx and fp feature widths, fdesc descriptor width."""
        super().__init__(); H = args.hid; s.N = N; s.nrel = nrel; L = args.layers
        s.pin = nn.Linear(fx + fp, H); s.emb = nn.Parameter(torch.randn(N - n, H) * 0.1)
        s.Ws = nn.ModuleList([nn.Linear(H, H) for _ in range(L)])
        s.Wr = nn.ParameterList([nn.Parameter(torch.randn(nrel, H, H) / np.sqrt(H)) for _ in range(L)])
        s.z = nn.Sequential(nn.Linear(fdesc, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        if args.cond == 'gate': s.gate = nn.Linear(32, L * nrel); nn.init.zeros_(s.gate.weight); nn.init.zeros_(s.gate.bias)
        hin = (0 if args.nograph else H) + fx + fp + 32
        s.head = nn.Sequential(nn.Linear(hin, 64), nn.ReLU(), nn.Dropout(args.drop), nn.Linear(64, 1))
        s.drop = nn.Dropout(args.drop)

    def cond(s, desc):
        """Map the disease descriptor to the context vector z_d and the relation gates.

        The gates are alpha = 2 sigmoid(W z_d + b), one per layer and relation type, so a gate of
        one leaves a relation unchanged, below one suppresses it and up to two amplifies it. With
        --cond none no gates are produced and the model is the ungated ablation.
        """
        z = s.z(desc); Bb = z.shape[0]; L = args.layers
        if args.cond == 'gate': return z, (2 * torch.sigmoid(s.gate(z))).view(Bb, L, s.nrel), None
        return z, None, None

    def forward(s, mats, xin, desc, rows, J=None):
        """Compute the residual for a batch of diseases.

        Args:
            mats: the message-passing matrices from relation_mats, empty under --nograph.
            xin:  (B, n, fx + fp) standardised protein features for each disease in the batch.
            desc: (B, fdesc) disease descriptors.
            rows: (B, k) indices of the proteins to score, which is a sampled subset during
                  training and all proteins at prediction time.

        Returns (B, k) residual values. Message passing is run over all N nodes for the whole
        batch at once and only the requested protein rows are gathered afterwards, because the
        graph is shared by every disease while the node features are not.
        """
        Bb = xin.shape[0]; H = args.hid; z, ga, be = s.cond(desc)
        if not args.nograph:
            h = torch.cat([s.pin(xin), s.emb[None].expand(Bb, -1, -1)], 1).transpose(0, 1).contiguous()   # (N, B, H)
            for l in range(args.layers):
                agg = 0
                for k, M in enumerate(mats):
                    m = torch.sparse.mm(M, h.view(s.N, -1)).view(s.N, Bb, H) @ s.Wr[l][k]
                    if args.cond == 'gate': m = m * ga[None, :, l, k, None]
                    agg = agg + m
                h = s.drop(F.relu(s.Ws[l](h) + agg))
            hp = h[:n].transpose(0, 1)                                                     # (B, n, H)
            feat = [torch.gather(hp, 1, rows[..., None].expand(-1, -1, H))]
        else: feat = []
        xr = torch.gather(xin, 1, rows[..., None].expand(-1, -1, xin.shape[2]))
        feat += [xr, z[:, None, :].expand(-1, rows.shape[1], -1)]
        return s.head(torch.cat(feat, -1)).squeeze(-1)


# ------------------------------------------------------------------ data
def prep():
    """Load and prepare everything that does not depend on the random seed.

    This is run once and reused by every seed. It loads the graph, standardises the per-disease
    protein features and the generic protein features, builds the disease descriptors and the
    message-passing matrices, loads the clinical prior, and assembles the training rows.

    Two label sets exist. The default uses every known target of a disease. With --tm the model is
    trained on time-matched labels instead, that is, only targets that had entered clinical
    development before the input date, which is what the article reports, and --tm_aux adds the
    full label set back as a down-weighted auxiliary objective.

    Returns the tuple consumed by run().
    """
    t = time.time(); A, Xd, R, info = graph_parts()
    X = np.load(f'{C.OUT}/X.npy', mmap_mode='r')
    if args.rewire >= 0: X = np.array(X); recompute_graph_feats(X, A, Xd, R); print('rewired feats %.0fs' % (time.time() - t), flush=True)
    keep = [i for i, f in enumerate(FX) if not any(f in FEAT_OF[d] for d in DROPS)]
    FP = np.load(f'{C.OUT}/FP.npy'); FP = (FP - FP.mean(0)) / (FP.std(0) + 1e-9)
    rs = np.random.default_rng(0); samp = np.asarray(X[rs.integers(0, NB, 200)], np.float32)[:, :, keep].reshape(-1, len(keep))
    mu, sd = samp.mean(0), samp.std(0) + 1e-6
    Xg = torch.empty((NB, n, len(keep)), dtype=torch.float16, device=dev)
    for j0 in range(0, NB, 64):
        xb = (np.asarray(X[j0:j0 + 64], np.float32)[:, :, keep] - mu) / sd
        Xg[j0:j0 + 64] = torch.tensor(np.clip(xb, -10, 10), dtype=torch.float16, device=dev)
    desc = torch.tensor(disease_desc(np.asarray(X) if args.rewire >= 0 else X, Xd, R), device=dev)
    if args.nodis:                      # disease-independent residual: h becomes a protein-level function
        Xg.zero_(); desc = torch.zeros_like(desc)
    mats, names, N, info2 = relation_mats(A, Xd, R) if not args.nograph else ([], [], n, {})
    info.update(info2); info['feats'] = [FX[i] for i in keep]; info['relations'] = names
    G = np.load(f'{C.OUT}/G_LRO.npy'); gfeat = torch.tensor(np.log1p(G * ctx['n_glob_dis']), device=dev)
    FPg = torch.tensor(FP, dtype=torch.float32, device=dev)
 # training rows
    TM = np.zeros((NB, n), bool); Y = np.zeros((NB, n), bool); BAD = np.zeros((NB, n), bool)
    for j, d in enumerate(pool):
        m = C3.train_mask(ctx, d)
        if args.noamb: m = np.ones(n, bool); m[ctx['seeds'][d]] = False; m[np.setdiff1d(ctx['excl'][d], ctx['train_pos'][d])] = False
        TM[j] = m; Y[j, ctx['train_pos'][d]] = True; Y[j] &= m
        BAD[j, ctx['train_pos'][d]] = True; BAD[j, ctx['excl'][d]] = True; BAD[j, ctx['seeds'][d]] = True
    gtrain = gfeat; aux = None
    if args.tm:
        sfx = f'_{args.tm_tag}' if args.tm_tag else ''
        z = np.load(f'{TMDIR}/tm_labels{sfx}{TMVAR}.npz'); nd = json.load(open(f'{TMDIR}/tm_stats{sfx}{TMVAR}.json'))['ndis_old']
        print('TM labels', f'{TMDIR}/tm_labels{sfx}{TMVAR}.npz', 'ndis_old', nd, flush=True)
        aux = (TM, Y, gfeat)
        Y = z['Y']; TM = ~z['EX']; BAD = z['EX'] | Y
        if args.noamb:                                       # restore ambiguous-T1 rows that EX removed only because of amb
            for j, d in enumerate(pool):
                a_ = np.setdiff1d(ctx['amb'][d], np.r_[ctx['seeds'][d], ctx['excl'][d], ctx['train_pos'][d]]).astype(int)
                TM[j, a_] = True; BAD[j, a_] = False
        for j, d in enumerate(pool): BAD[j, ctx['seeds'][d]] = True
        gtrain = torch.tensor(np.log1p(z['G16'] * (nd - 1)), device=dev)
        info['tm_pos'] = int(Y.sum())
    info['gtrain'] = gtrain; info['aux'] = aux
    print('prep %.0fs relations=%s feats=%d' % (time.time() - t, names, len(keep)), flush=True)
    return Xg, FPg, desc, mats, N, gfeat, TM, Y, BAD, info


def batch_rows(js, TM, Y, rng):
    """Sample the scored rows for one training batch.

    For each disease in `js` the row holds all of its positives, padded to the batch maximum, then
    up to --nneg negatives sampled without replacement from its training mask. Scoring every
    protein for every disease each step would be far more expensive and would not change the
    ranking objective, which only needs positives against a sample of negatives.

    Returns (rows, ispos, valid), each (B, k), where `valid` marks the padding.
    """
    P = [np.where(Y[j])[0] for j in js]; mp = max(1, max(len(p) for p in P)); k = mp + args.nneg
    rows = np.zeros((len(js), k), int); ispos = np.zeros((len(js), k), bool); valid = np.zeros((len(js), k), bool)
    for b, j in enumerate(js):
        p = P[b]; neg = np.where(TM[j] & ~Y[j])[0]; neg = rng.choice(neg, min(args.nneg, len(neg)), replace=False)
        rows[b, :len(p)] = p; ispos[b, :len(p)] = True; valid[b, :len(p)] = True
        rows[b, mp:mp + len(neg)] = neg; valid[b, mp:mp + len(neg)] = True
    return rows, ispos, valid


def listwise(s, ispos, valid):
    """Sampled listwise ranking loss.

    For each positive, the negative log probability of that positive against all sampled negatives
    of its own disease. The sum is divided by the total number of positives in the batch, so a
    disease with many positives contributes proportionally more to the gradient. The alternative,
    averaging within each disease first, is evaluated in
    code/evaluation/analysis_disease_equal_weighting.py.
    """
    neg = s.masked_fill(~(valid & ~ispos), -1e9); lse_neg = torch.logsumexp(neg, 1, keepdim=True)
    lp = s - torch.logaddexp(s, lse_neg)
    return -(lp * ispos).sum() / ispos.sum().clamp(min=1)


def fit_a(gfeat, TM, Y, seed):
    """Fit the scaling coefficient a of the clinical prior, with the residual set to zero.

    This solves the same ranking objective using only a g(p|d), so `a` is whatever scale makes the
    prior alone rank best. It is then held fixed while the residual is trained, which gives a fixed
    reference against which the additional contribution of the residual can be read. Fixing `a`
    does not constrain the residual to be independent of or orthogonal to the prior.

    Returns (a, final loss of the prior-only model).
    """
    rng = np.random.default_rng(seed); a = torch.zeros(1, device=dev, requires_grad=True); opt = torch.optim.Adam([a], lr=0.05)
    tr = [j for j in range(NB) if Y[j].any()]
    for it in range(300):
        js = rng.choice(tr, 64, replace=False); rows, ispos, valid = batch_rows(js, TM, Y, rng)
        R_ = torch.tensor(rows, device=dev); g = torch.gather(gfeat[torch.tensor(js, device=dev)], 1, R_)
        loss = listwise(a * g, torch.tensor(ispos, device=dev), torch.tensor(valid, device=dev))
        opt.zero_grad(); loss.backward(); opt.step()
    return float(a.item()), float(loss.item())


def run(seed, data):
    """Train one seed and score every disease-protein pair.

    Fits `a` first, then trains the residual with `a` frozen, then runs a full forward pass over all
    proteins for every disease in the pool.

    Returns (S, Hm, metadata, gates): S is the final score a g + h, Hm the residual alone, and gates
    the fitted relation gates when the model is gated.
    """
    Xg, FPg, desc, mats, N, gfeat, TM, Y, BAD, info = data
    gtr = info['gtrain']; aux = info['aux']
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    a, la = fit_a(gtr, TM, Y, seed); print(f'seed {seed} g-scale a={a:.3f} (g-only loss {la:.3f})', flush=True)
    fx, fp = Xg.shape[2], FPg.shape[1]
    net = HNet(N, len(mats), fx, fp, desc.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-5)
    tr = [j for j in range(NB) if Y[j].any()]
    if aux is not None and args.tm_aux > 0: tr = [j for j in range(NB) if Y[j].any() or aux[1][j].any()]
    t = time.time(); log = []
    for ep in range(args.epochs):
        net.train(); perm = rng.permutation(tr); tot = 0.0; nb_ = 0
        for b0 in range(0, len(perm), args.batch):
            js = perm[b0:b0 + args.batch]; rows, ispos, valid = batch_rows(js, TM, Y, rng)
            J = torch.tensor(js, device=dev); R_ = torch.tensor(rows, device=dev)
            ip = torch.tensor(ispos, device=dev); vl = torch.tensor(valid, device=dev)
            xin = torch.cat([Xg[J].float(), FPg[None].expand(len(js), -1, -1)], -1)
            hv = net(mats, xin, desc[J], R_, J); gv = torch.gather(gtr[J], 1, R_)
            loss = listwise(a * gv + hv, ip, vl)
            if aux is not None and args.tm_aux > 0:              # auxiliary all-input-label ranking loss (same diseases)
                ja = [j for j in js if aux[1][j].any()]
                if ja:
                    rows2, ip2, vl2 = batch_rows(ja, aux[0], aux[1], rng); Ja = torch.tensor(ja, device=dev); R2 = torch.tensor(rows2, device=dev)
                    xa = torch.cat([Xg[Ja].float(), FPg[None].expand(len(ja), -1, -1)], -1)
                    ha = net(mats, xa, desc[Ja], R2, Ja); ga = torch.gather(aux[2][Ja], 1, R2)
                    loss = loss + args.tm_aux * listwise(a * ga + ha, torch.tensor(ip2, device=dev), torch.tensor(vl2, device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb_ += 1
        log.append(round(tot / nb_, 4))
        if ep % 5 == 0 or ep == args.epochs - 1: print(f'seed {seed} ep {ep} loss {tot / nb_:.4f} {time.time() - t:.0f}s', flush=True)
    net.eval(); S = np.zeros((NB, n), np.float32); Hm = np.zeros((NB, n), np.float32); allr = torch.arange(n, device=dev)
    with torch.no_grad():
        for b0 in range(0, NB, args.batch):
            js = np.arange(b0, min(NB, b0 + args.batch)); J = torch.tensor(js, device=dev)
            xin = torch.cat([Xg[J].float(), FPg[None].expand(len(js), -1, -1)], -1)
            hv = net(mats, xin, desc[J], allr[None].expand(len(js), -1).contiguous(), J); gv = gfeat[J]
            Hm[js] = hv.cpu().numpy(); S[js] = (a * gv + hv).cpu().numpy()
    gates = None
    if args.cond == 'gate' and not args.nograph:
        with torch.no_grad(): gates = net.cond(desc)[1].cpu().numpy()      # (NB, L, R)
    return S, Hm, dict(a=a, train_log=log, secs=time.time() - t), gates


if __name__ == '__main__':
    data = prep(); meta = dict(args=vars(args), info={k: v for k, v in data[-1].items() if k not in ('gtrain', 'aux')})
    for s in [int(x) for x in args.seeds.split(',')]:
        S, Hm, m, gates = run(s, data); assert np.isfinite(S).all()
        np.save(f'{OUTD}/s{s}.npy', S); meta[f'seed{s}'] = m
        if args.save_h:
            os.makedirs(f'{OUTD}_honly', exist_ok=True); np.save(f'{OUTD}_honly/s{s}.npy', Hm)
        if gates is not None: np.save(f'{SCROOT}/gates_{args.name}_s{s}.npy', gates)
        json.dump(meta, open(f'{OUTD}.json', 'w'), indent=1); print('saved', args.name, s, flush=True)
