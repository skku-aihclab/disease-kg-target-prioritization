"""
Exports a built window as plain tables (nodes, edges, disease seeds, diseases) together with the
per-window statistics reported in the article. Edge construction here reproduces relation_mats() in
code/model/model_train.py, so the exported graph is the model input and not a separate reconstruction.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import os, sys, json, pickle, hashlib, glob
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = os.environ.get('DKG_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, os.path.join(ROOT, 'code', 'graph_construction'))
import data_paths as dp
OUT = os.environ.get('DKG_EXPORT', f'{ROOT}/export'); os.makedirs(OUT, exist_ok=True)
WIN = [('wm2', 2017), ('wm1', 2019), ('val', 2021), ('test', 2023)]
# display names (labels only; not model inputs)
sym = pd.concat(pd.read_parquet(f, columns=['id', 'approvedSymbol']) for f in glob.glob(f'{dp.DATA}/ot_26.09/target/*.parquet'))
SYM = dict(zip(sym.id, sym.approvedSymbol))
h = pd.read_csv(f'{dp.DATA}/hgnc/hgnc_complete_set_2023-06-01.txt', sep='\t', usecols=['symbol', 'ensembl_gene_id'], dtype=str).dropna()
for e, s in zip(h.ensembl_gene_id, h.symbol): SYM.setdefault(e, s)
RXN = {}
for f in [f'{dp.DATA}/reactome_current/ReactomePathways.txt', f'{dp.DATA}/reactome_2017-06/ReactomePathways.txt']:
    t = pd.read_csv(f, sep='\t', header=None, names=['id', 'name', 'sp']); RXN.update(dict(zip(t.id, t.name)))
t = pd.read_csv(f'{dp.PROC}/reactome_ot2306_pathways.tsv', sep='\t'); RXN.update(dict(zip(t.id, t.label)))
summary = {}
for w, yr in WIN:
    c = pickle.load(open(f"{os.environ.get('DKG_WORK', ROOT + '/work')}/{w}/ctx.pkl", 'rb')); n = c['n']; st = c['st']; genes = c['genes']
    terms = st['terms']; pws = c['pws']; T = len(terms)
    RXw = dict(RXN); rm = dp.bundle(w, 'reactome_members'); RXw.update(dict(zip(rm.pathwayId, rm.pathway)))
    gt = dp.bundle(w, 'go_terms').set_index('id')
    nodes = pd.concat([
        pd.DataFrame(dict(node_id=genes, node_type='protein', name=[SYM.get(g, '') for g in genes], namespace='')),
        pd.DataFrame(dict(node_id=terms, node_type='go_term', name=gt.loc[terms, 'name'].values, namespace=gt.loc[terms, 'namespace'].values)),
        pd.DataFrame(dict(node_id=pws, node_type='reactome_pathway', name=[RXw.get(p, '') for p in pws], namespace=''))], ignore_index=True)
    nodes.insert(0, 'node_index', np.arange(len(nodes)))
    a = sp.triu(c['A'], 1).tocoo()
    e_ppi = pd.DataFrame(dict(source=np.array(genes)[a.row], target=np.array(genes)[a.col], relation='interacts_with', subtype='STRING_combined', weight=np.round(a.data, 3)))
    x = st['Xd']['all'].tocoo()
    e_go = pd.DataFrame(dict(source=np.array(genes)[x.row], target=np.array(terms)[x.col], relation='annotated_with', subtype='GAF_direct', weight=1.0))
    isa = {(cc, p) for cc, ps in enumerate(st['isa']) for p in ps}; part = {(cc, p) for cc, ps in enumerate(st['part']) for p in ps}
    ch = [(cc, p) for cc, ps in enumerate(st['par_cl']) for p in ps]
    e_gh = pd.DataFrame(dict(source=[terms[cc] for cc, _ in ch], target=[terms[p] for _, p in ch], relation='go_child_of',
                             subtype=['is_a+part_of' if (k in isa and k in part) else ('is_a' if k in isa else 'part_of') for k in ch], weight=1.0))
    r = c['R'].tocoo(); low = set(zip(rm[rm.ENSG.isin(c['idx'])].ENSG, rm[rm.ENSG.isin(c['idx'])].pathwayId))
    src_g = np.array(genes)[r.row]; tgt_p = np.array(pws)[r.col]
    e_rx = pd.DataFrame(dict(source=src_g, target=tgt_p, relation='member_of',
                             subtype=['lowest_level' if (g, p) in low else 'ancestor_propagated' for g, p in zip(src_g, tgt_p)], weight=1.0))
    rh = dp.bundle(w, 'reactome_hierarchy'); ps_ = set(pws); rh = rh[rh.parent.isin(ps_) & rh.child.isin(ps_)]
    e_rh = pd.DataFrame(dict(source=rh.child.values, target=rh.parent.values, relation='subpathway_of', subtype='Reactome_hierarchy', weight=1.0))
    edges = pd.concat([e_ppi, e_go, e_gh, e_rx, e_rh], ignore_index=True)
    assert not edges.duplicated(['source', 'target', 'relation']).any() and (edges.source != edges.target).all()
 # disease seeds: long form per non-drug, non-literature datasource, score > 0.1 (max over rows == model seed score)
    s = dp.bundle(w, 'seeds_long'); s = s[(s.lit == 0) & (s.score > 0.1) & s.targetId.isin(c['idx'])]
    D = dp.bundle(w, 'diseases'); pool = set(D[D.eligible_train].disease_2609)
    s = s[s.d26.isin(pool)].rename(columns={'d26': 'disease_id', 'd_in': 'disease_id_input_release', 'targetId': 'protein_id', 'datasourceId': 'datasource', 'datatypeId': 'datatype'})
    s = s[['disease_id', 'disease_id_input_release', 'protein_id', 'datatype', 'datasource', 'score']].sort_values(['disease_id', 'protein_id', 'datasource'])
    s.insert(3, 'protein_symbol', s.protein_id.map(SYM).fillna(''))
    chk = s.groupby(['disease_id', 'protein_id']).score.max(); ref = dp.seeds(w, 'nodrug_nolit', 0.1); ref = ref[ref.disease_2609.isin(pool) & ref.targetId.isin(c['idx'])]
    assert len(chk) == len(ref)
    dis = D[D.eligible_train][['disease_2609', 'name', 'neuro', 'input_ids']].rename(columns={'disease_2609': 'disease_id', 'neuro': 'nervous_system_disease'})
    dis['input_ids'] = dis.input_ids.map(lambda v: ';'.join(v) if v is not None and not isinstance(v, str) else (v or ''))
    dis['n_seed_proteins'] = dis.disease_id.map(chk.reset_index().groupby('disease_id').size()).fillna(0).astype(int)
    d = f'{OUT}/kg_{yr}'; os.makedirs(d, exist_ok=True)
    for nm, df in [('nodes', nodes), ('edges', edges), ('disease_seeds', s), ('diseases', dis)]:
        df.to_csv(f'{d}/{nm}.tsv.gz', sep='\t', index=False)
    summary[yr] = dict(window=w, nodes=nodes.node_type.value_counts().to_dict(), edges=edges.groupby(['relation', 'subtype']).size().astype(int).to_dict(),
                       missing_names=nodes[nodes.name.fillna('') == ''].node_type.value_counts().to_dict(),
                       seed_rows=len(s), seed_pairs=int(len(chk)), diseases=len(dis), isolated_proteins=int(
                           len(set(genes) - set(e_ppi.source) - set(e_ppi.target) - set(e_go.source) - set(e_rx.source))))
    summary[yr]['edges'] = {f'{k[0]}|{k[1]}': v for k, v in summary[yr]['edges'].items()}
    print(yr, json.dumps(summary[yr]), flush=True)
json.dump(summary, open(f'{OUT}/release_summary.json', 'w'), indent=1)
with open(f'{OUT}/SHA256SUMS', 'w') as fh:
    for f in sorted(glob.glob(f'{OUT}/kg_*/*.tsv.gz')):
        fh.write(hashlib.sha256(open(f, 'rb').read()).hexdigest() + '  ' + os.path.relpath(f, OUT) + '\n')
