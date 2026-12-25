"""
Variant of the Gene Ontology and Reactome build for the 2021 input date, which uses a different
archived release layout.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import sys, glob, gzip, json, pandas as pd
R = sys.argv[1]; P = f'{R}/proc'; st = {}; TAG = 't1m_2021-06-16'


def parse_obo(fn):
    """Parse a Gene Ontology OBO file into terms and hierarchy edges.

    Identical to the parser in 03_build_go_reactome.py. It is repeated here because the 2021
    archived release has a different directory layout and this script is run on its own.
    """
    terms, edges, cur, ver = [], [], None, None
    for l in open(fn):
        l = l.rstrip('\n')
        if l.startswith('data-version:'): ver = l.split(': ', 1)[1]
        if l == '[Term]': cur = dict(id=None, name=None, namespace=None, obsolete=0, alt_ids=[]); terms.append(cur); continue
        if l.startswith('[') and l != '[Term]': cur = None; continue
        if cur is None or ': ' not in l: continue
        k, v = l.split(': ', 1)
        if k == 'id': cur['id'] = v
        elif k == 'name': cur['name'] = v
        elif k == 'namespace': cur['namespace'] = v
        elif k == 'is_obsolete' and v == 'true': cur['obsolete'] = 1
        elif k == 'alt_id': cur['alt_ids'].append(v)
        elif k == 'replaced_by': cur['replaced_by'] = v
        elif k == 'is_a': edges.append((cur['id'], 'is_a', v.split(' ! ')[0].strip()))
        elif k == 'relationship':
            r, t = v.split(' ! ')[0].split()[:2]
            edges.append((cur['id'], r, t))
    t = pd.DataFrame(terms); t['alt_ids'] = t.alt_ids.apply(';'.join)
    return ver, t, pd.DataFrame(edges, columns=['child', 'rel', 'parent'])


ver, t, e = parse_obo(f'{R}/go_2021-06-16/go-basic.obo')
t.to_csv(f'{P}/go_terms_{TAG}.tsv', sep='\t', index=False); e.to_csv(f'{P}/go_edges_{TAG}.tsv', sep='\t', index=False)
st['go_version'] = ver; st['go_terms'] = int((t.obsolete == 0).sum()); st['go_obsolete'] = int(t.obsolete.sum())
for r, n in e.rel.value_counts().items(): st[f'go_edges_{r}'] = int(n)
# UniProt map
tg = pd.read_parquet(f'{R}/ot_21.06/targets', columns=['id', 'proteinAnnotations', 'go', 'reactome'])
m = {}
for g, pa in zip(tg.id, tg.proteinAnnotations):
    if pa is None: continue
    for a in [pa.get('id')] + list(pa.get('accessions') if pa.get('accessions') is not None else []):
        if a: m.setdefault(a, set()).add(g)
al = pd.read_csv(f'{R}/string_v11.5/9606.protein.aliases.v11.5.txt.gz', sep='\t', skiprows=1, names=['p', 'alias', 'src'])
e2g = pd.read_csv(f'{P}/string_v11.5_ensp2ensg.tsv', sep='\t').dropna(subset=['ENSG']).set_index('ENSP').ENSG
u = al[al.src.str.contains('UniProt_AC')]; fb = {}
for p, a in zip(u.p, u.alias):
    if p in e2g.index: fb.setdefault(a, set()).add(e2g[p])
rows, date = [], None
with gzip.open(f'{R}/go_2021-06-16/goa_human.gaf.gz', 'rt') as f:
    for l in f:
        if l.startswith('!'):
            if l.startswith('!date-generated') or l.startswith('!Generated'): date = date or l.strip()
            continue
        c = l.rstrip('\n').split('\t')
        if c[0] != 'UniProtKB': continue
        rows.append((c[1], c[2], c[3], c[4], c[6], c[8], c[5]))
g = pd.DataFrame(rows, columns=['uniprot', 'symbol', 'qualifier', 'go', 'evidence', 'aspect', 'reference'])
acc = g.uniprot.str.split('-').str[0]
src = acc.map(lambda a: 'ot' if a in m else ('string' if a in fb else 'unmapped'))
ens = acc.map(lambda a: sorted(m.get(a) or fb.get(a) or []))
g = g.assign(map_src=src, ENSG=ens)
st.update(gaf_header_date=date, gaf_rows=len(g), gaf_uniprot=int(acc.nunique()), gaf_uniprot_mapped_ot=int(acc[src == 'ot'].nunique()),
          gaf_uniprot_mapped_string=int(acc[src == 'string'].nunique()), gaf_uniprot_unmapped=int(acc[src == 'unmapped'].nunique()))
g[src == 'unmapped'][['uniprot', 'symbol']].drop_duplicates().to_csv(f'{P}/go_annot_{TAG}_unmapped_uniprot.tsv', sep='\t', index=False)
g = g[src != 'unmapped'].explode('ENSG'); g.to_csv(f'{P}/go_annot_{TAG}_ensg.tsv.gz', sep='\t', index=False, compression='gzip')
st['gaf_ensg_annotated'] = int(g.ENSG.nunique())
# OT 21.06 targets.go / reactome
go = [(gid, x['id'], x['value'].get('evidence'), x['value'].get('term', '')[:1], x['value'].get('project'))
      for gid, L in zip(tg.id, tg.go) if L is not None for x in L]
go = pd.DataFrame(go, columns=['ENSG', 'go', 'evidence', 'aspect', 'source'])
go.to_csv(f'{P}/go_ot_ot2106_ensg.tsv.gz', sep='\t', index=False, compression='gzip')
pw = pd.DataFrame([(gid, x) for gid, L in zip(tg.id, tg.reactome) if L is not None for x in L], columns=['ENSG', 'pathwayId'])
rt = pd.read_parquet(f'{R}/ot_21.06/reactome')
st['ot2106_reactome_dataset_cols'] = list(rt.columns)
pname = dict(zip(rt.id, rt.label)) if 'label' in rt.columns else (dict(zip(rt.id, rt.name)) if 'name' in rt.columns else {})
pw['pathway'] = pw.pathwayId.map(pname); pw.to_csv(f'{P}/reactome_ot_ot2106_ensg.tsv', sep='\t', index=False)
hh = [(p, x) for x, ps in zip(rt.id, rt.parents) if ps is not None for p in ps]
pd.DataFrame(hh, columns=['parent', 'child']).to_csv(f'{P}/reactome_ot2106_hierarchy.tsv', sep='\t', index=False)
st.update(ot_go_rows=len(go), ot_go_ensg=int(go.ENSG.nunique()), reactome_rows=len(pw), reactome_ensg=int(pw.ENSG.nunique()),
          reactome_pathways_used=int(pw.pathwayId.nunique()), reactome_dataset_pathways=len(rt), reactome_hierarchy_edges=len(hh))
json.dump(st, open(f'{P}/go_reactome_2106_stats.json', 'w'), indent=1, default=str); print(json.dumps(st, indent=1, default=str))
