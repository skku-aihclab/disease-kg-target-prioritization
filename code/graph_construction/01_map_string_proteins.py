"""
Maps STRING protein identifiers to Ensembl gene identifiers and gene symbols for a given STRING
release, and writes the identifier table used by every later step. Identifier consistency across
STRING, Ensembl and UniProt is the main source of silent error in this pipeline, so the mapping is
built once here and reused rather than recomputed.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import sys, os, glob, json, numpy as np, pandas as pd
R = sys.argv[1]; S = f'{R}/string_v12'; P = f'{R}/proc'; os.makedirs(P, exist_ok=True)
al = pd.read_csv(f'{S}/9606.protein.aliases.v12.0.txt.gz', sep='\t', skiprows=1, names=['p', 'alias', 'src'])
info = pd.read_csv(f'{S}/9606.protein.info.v12.0.txt.gz', sep='\t', skiprows=1, names=['p', 'name', 'size', 'ann'], usecols=[0, 1])
prots = set(info.p); st = dict(string_proteins=len(prots))

def ot_targets(rel_dir):
    """Load the Open Targets target table of one release, or None if that release is not present."""
    fs = sorted(glob.glob(rel_dir + '/*.parquet'))
    if not fs: return None
    t = pd.concat(pd.read_parquet(f, columns=['id', 'approvedSymbol', 'proteinIds', 'biotype']) for f in fs)
    return t
T = {}
for k, d in [('ot2609', f'{R}/ot_26.09/target'), ('ot2306', f'{R}/ot_23.06/targets')]:
    try: T[k] = ot_targets(d)
    except Exception as e: print('WARN cannot read', d, e); T[k] = None

mp = {}; otmap = {}
def add(df, meth):
    """Record identifier mappings found by one method, without overwriting an earlier method.

    Methods are applied in order of reliability, so the first method that maps a protein wins and
    later, weaker methods only fill gaps. The method name is kept for each mapping so that the
    provenance of every edge can be audited.
    """
    df = df[df.p.isin(prots)]
    g = df.groupby('p').alias.agg(lambda s: sorted(set(s)))
    if meth.endswith('proteinIds'): otmap[meth] = g
    for p, ens in g.items():
        if p not in mp: mp[p] = (ens, meth)
for src, meth in [('Ensembl_gene', 'alias_Ensembl_gene'), ('Ensembl_HGNC_ensembl_gene_id', 'alias_HGNC_ensembl_gene_id')]:
    a = al[al.src.str.split(' ').apply(lambda x: src in x) & al.alias.str.startswith('ENSG')]
    add(a, meth)
for k in ['ot2609', 'ot2306']:
    t = T[k]
    if t is None: continue
    rows = []
    for gid, pids in zip(t.id, t.proteinIds):
        if pids is None: continue
        for x in pids:
            if x['source'] == 'ensembl_PRO': rows.append(('9606.' + x['id'], gid))
    add(pd.DataFrame(rows, columns=['p', 'alias']), f'{k}_proteinIds')
    sym = t.drop_duplicates('approvedSymbol', keep=False).set_index('approvedSymbol').id
    nm = info[info.name.isin(sym.index)]
    add(pd.DataFrame({'p': nm.p, 'alias': nm.name.map(sym)}), f'{k}_symbol')
m = pd.DataFrame([(p, e[0], meth, len(e)) for p, (e, meth) in mp.items()], columns=['ENSP', 'ENSG', 'method', 'n_ensg_candidates'])
# one-to-many: keep first ENSG by (in OT 26.09 target set) then lexicographic; record count
ot26 = set(T['ot2609'].id) if T['ot2609'] is not None else set()
ot23 = set(T['ot2306'].id) if T['ot2306'] is not None else set()
best = {}
for p, (e, meth) in mp.items():
    best[p] = sorted(e, key=lambda g: (g not in ot26, g not in ot23, g))[0]
m['ENSG'] = m.ENSP.map(best)
m = pd.concat([m, pd.DataFrame({'ENSP': sorted(prots - set(m.ENSP)), 'ENSG': None, 'method': 'unmapped', 'n_ensg_candidates': 0})])
m['in_ot2609_target'] = m.ENSG.isin(ot26).astype(int); m['in_ot2306_target'] = m.ENSG.isin(ot23).astype(int)
m = m.merge(info.rename(columns={'p': 'ENSP', 'name': 'string_name'}), on='ENSP', how='left')
m.to_csv(f'{P}/string_ensp2ensg.tsv', sep='\t', index=False)
st.update({f'method_{k}': int(v) for k, v in m.method.value_counts().items()})
st['mapped'] = int(m.ENSG.notna().sum()); st['unmapped'] = int(m.ENSG.isna().sum())
st['ensp_with_multiple_ensg'] = int((m.n_ensg_candidates > 1).sum())
st['distinct_ensg'] = int(m.ENSG.nunique()); st['ensg_shared_by_multiple_ensp'] = int((m.dropna(subset=['ENSG']).ENSG.value_counts() > 1).sum())
st['ot_target_tables_found'] = [k for k in T if T[k] is not None]
if ot26: st['mapped_ensg_in_ot2609_target'] = int(m[m.ENSG.notna()].in_ot2609_target.sum()); st['mapped_ensg_not_in_ot2609'] = int((m.ENSG.notna() & (m.in_ot2609_target == 0)).sum())
if ot23: st['mapped_ensg_in_ot2306_target'] = int(m[m.ENSG.notna()].in_ot2306_target.sum()); st['mapped_ensg_not_in_ot2306'] = int((m.ENSG.notna() & (m.in_ot2306_target == 0)).sum())
if ot26:
    pc = T['ot2609'][T['ot2609'].biotype == 'protein_coding'].id
    st['ot2609_protein_coding_targets'] = int(len(pc)); st['ot2609_protein_coding_covered_by_string'] = int(pc.isin(set(m.ENSG)).sum())
# agreement of STRING's own ENSP->ENSG with OT target proteinIds (same ENSP)
for k, g in otmap.items():
    b = m.set_index('ENSP').ENSG
    common = [p for p in g.index if p in b.index and isinstance(b[p], str)]
    st[f'agree_{k}_ensp_found'] = len(common)
    st[f'agree_{k}_same_ensg'] = int(sum(b[p] in g[p] for p in common))
um = m[m.method == 'unmapped']; um.to_csv(f'{P}/string_unmapped.tsv', sep='\t', index=False)
e2g = m.dropna(subset=['ENSG']).set_index('ENSP').ENSG

def edges(fn, cols, thr, out):
    """Read one STRING link file, map both endpoints to Ensembl genes and write the gene-level edges.

    The file is read in chunks because it does not fit in memory. Edges whose endpoints do not both
    map are dropped and counted. Endpoints are then sorted within each pair so that an undirected
    edge appears once, self-loops are removed, and duplicate gene pairs that arise when several
    proteins map to one gene are collapsed by taking the maximum score.

    Returns (number of raw rows read, the edge table).
    """
    tot = kept = 0; parts = []
    for ch in pd.read_csv(f'{S}/{fn}', sep=' ', chunksize=2_000_000):
        tot += len(ch)
        ch = ch[ch.combined_score >= thr] if thr else ch
        ch = ch.assign(g1=ch.protein1.map(e2g), g2=ch.protein2.map(e2g))
        lost = ch.g1.isna() | ch.g2.isna(); kept += int((~lost).sum())
        parts.append(ch[~lost])
    e = pd.concat(parts)
    a, b = np.minimum(e.g1, e.g2), np.maximum(e.g1, e.g2)
    e = e.assign(ENSG1=a, ENSG2=b)[['ENSG1', 'ENSG2'] + cols]
    e = e[e.ENSG1 != e.ENSG2].groupby(['ENSG1', 'ENSG2'], as_index=False).max()
    e.to_csv(out, sep='\t', index=False, compression='gzip')
    return tot, e

CH = ['neighborhood', 'fusion', 'cooccurence', 'coexpression', 'experimental', 'database', 'textmining', 'combined_score']
# full (thr 0) to allow no-textmining recombination, then filter
tot, e_all = edges('9606.protein.links.detailed.v12.0.txt.gz', CH, 0, f'{P}/string_v12_all_ensg.tsv.gz')
st['links_rows_raw_directed'] = tot; st['links_undirected_ensg_all'] = len(e_all)
e7 = e_all[e_all.combined_score >= 700]; e7.to_csv(f'{P}/string_v12_combined700_ensg.tsv.gz', sep='\t', index=False, compression='gzip')
st['links_combined700_undirected_ensg'] = len(e7); st['links_combined700_nodes'] = int(len(set(e7.ENSG1) | set(e7.ENSG2)))
# STRING combination without textmining (prior p=0.041, channel scores /1000, remove prior, 1-prod(1-s), add prior back)
pr = 0.041
def nopri(s):
    """Remove STRING's prior correction from a score, giving the evidence-only score in [0, 1]."""
    s = s / 1000.0
    return np.clip((s - pr) / (1 - pr), 0, 1)
chs = ['neighborhood', 'fusion', 'cooccurence', 'coexpression', 'experimental', 'database']
prod = np.ones(len(e_all))
for c in chs: prod *= 1 - nopri(e_all[c].values)
tot_nt = 1 - prod; tot_nt = tot_nt + pr * (1 - tot_nt)
e_nt = e_all.assign(combined_notm=np.round(tot_nt * 1000).astype(int))
e_nt = e_nt[e_nt.combined_notm >= 700]
e_nt.to_csv(f'{P}/string_v12_combined700_notm_ensg.tsv.gz', sep='\t', index=False, compression='gzip')
st['links_combined700_notextmining_undirected_ensg'] = len(e_nt); st['links_combined700_notextmining_nodes'] = int(len(set(e_nt.ENSG1) | set(e_nt.ENSG2)))
tot, ep = edges('9606.protein.physical.links.detailed.v12.0.txt.gz', ['experimental', 'database', 'textmining', 'combined_score'], 700, f'{P}/string_v12_physical700_ensg.tsv.gz')
st['physical_rows_raw_directed'] = tot; st['physical700_undirected_ensg'] = len(ep); st['physical700_nodes'] = int(len(set(ep.ENSG1) | set(ep.ENSG2)))
json.dump(st, open(f'{P}/string_map_stats.json', 'w'), indent=1); print(json.dumps(st, indent=1))
