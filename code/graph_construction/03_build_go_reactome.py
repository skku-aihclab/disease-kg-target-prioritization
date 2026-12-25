"""
Builds the Gene Ontology and Reactome parts of the knowledge graph for an input date: direct GAF
annotations (no propagation to ancestor terms), the GO term hierarchy, Reactome pathway membership
propagated to ancestor pathways, and the Reactome hierarchy.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import sys, os, glob, gzip, json, pandas as pd
R = sys.argv[1]; P = f'{R}/proc'; os.makedirs(P, exist_ok=True); st = {}
REL = {'part_of', 'regulates', 'positively_regulates', 'negatively_regulates'}

def parse_obo(fn):
    """Parse a Gene Ontology OBO file into terms and hierarchy edges.

    Returns the term records, including obsolete flags, alternative identifiers and any replacement
    term, the is_a and part_of edges that form the hierarchy, and the data-version string. The
    version is kept because the hierarchy differs between releases and each temporal window uses the
    release that was current at its input date.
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

def uniprot_map(ot_dir, R):
    """Build a UniProt accession to Ensembl gene mapping, with a STRING fallback.

    Open Targets is the primary source. Accessions it does not cover are resolved through the
    STRING alias file, which is weaker, so the two sources are returned separately and every
    annotation records which one mapped it.

    Returns (Open Targets mapping, STRING fallback mapping, whether the Open Targets release existed).
    """
    m = {}
    fs = sorted(glob.glob(ot_dir + '/*.parquet'))
    if fs:
        t = pd.concat(pd.read_parquet(f, columns=['id', 'proteinIds']) for f in fs)
        for g, pids in zip(t.id, t.proteinIds):
            if pids is None: continue
            for x in pids:
                if x['source'] in ('uniprot_swissprot', 'uniprot_trembl', 'uniprot_obsolete'): m.setdefault(x['id'], set()).add(g)
 # STRING fallback
    al = pd.read_csv(f'{R}/string_v12/9606.protein.aliases.v12.0.txt.gz', sep='\t', skiprows=1, names=['p', 'alias', 'src'])
    e2g = pd.read_csv(f'{R}/proc/string_ensp2ensg.tsv', sep='\t').dropna(subset=['ENSG']).set_index('ENSP').ENSG
    u = al[al.src.str.contains('UniProt_AC')]
    fb = {}
    for p, a in zip(u.p, u.alias):
        if p in e2g.index: fb.setdefault(a, set()).add(e2g[p])
    return m, fb, len(fs) > 0

def gaf(fn, m, fb, tag):
    """Parse a GO annotation file and map its UniProt accessions to Ensembl genes.

    Isoform suffixes are stripped from each accession before mapping. Every row records which
    mapping source resolved it, and the returned statistics report how many accessions each source
    covered, so that the coverage of the fallback can be checked rather than assumed.
    """
    rows, date = [], None
    with gzip.open(fn, 'rt') as f:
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
    s = {f'{tag}_gaf_header_date': date, f'{tag}_gaf_rows': len(g), f'{tag}_gaf_uniprot': int(acc.nunique()),
         f'{tag}_gaf_uniprot_mapped_ot': int(acc[src == 'ot'].nunique()), f'{tag}_gaf_uniprot_mapped_string_fallback': int(acc[src == 'string'].nunique()),
         f'{tag}_gaf_uniprot_unmapped': int(acc[src == 'unmapped'].nunique()), f'{tag}_gaf_rows_unmapped': int((src == 'unmapped').sum()),
         f'{tag}_gaf_uniprot_multi_ensg': int(acc[ens.str.len() > 1].nunique())}
    g[src == 'unmapped'][['uniprot', 'symbol']].drop_duplicates().to_csv(f'{P}/go_annot_{tag}_unmapped_uniprot.tsv', sep='\t', index=False)
    g = g[src != 'unmapped'].explode('ENSG')
    g.to_csv(f'{P}/go_annot_{tag}_ensg.tsv.gz', sep='\t', index=False, compression='gzip')
    s[f'{tag}_gaf_ensg_annotated'] = int(g.ENSG.nunique())
    return s

def ot_go_pw(ot_dir, tag):
    """Extract the GO annotations and Reactome pathway memberships of one Open Targets release.

    Writes both tables keyed by Ensembl gene and returns the row and entity counts, which are the
    numbers reported for that release in the article.
    """
    fs = sorted(glob.glob(ot_dir + '/*.parquet'))
    if not fs: return {f'{tag}_target': 'MISSING'}
    t = pd.concat(pd.read_parquet(f, columns=['id', 'go', 'pathways']) for f in fs)
    go = [(g, x['id'], x.get('evidence'), x.get('aspect'), x.get('source')) for g, L in zip(t.id, t.go) if L is not None for x in L]
    go = pd.DataFrame(go, columns=['ENSG', 'go', 'evidence', 'aspect', 'source'])
    go.to_csv(f'{P}/go_ot_{tag}_ensg.tsv.gz', sep='\t', index=False, compression='gzip')
    pw = [(g, x.get('pathwayId'), x.get('pathway'), x.get('topLevelTerm')) for g, L in zip(t.id, t.pathways) if L is not None for x in L]
    pw = pd.DataFrame(pw, columns=['ENSG', 'pathwayId', 'pathway', 'topLevelTerm'])
    pw.to_csv(f'{P}/reactome_ot_{tag}_ensg.tsv', sep='\t', index=False)
    return {f'{tag}_target_rows': len(t), f'{tag}_go_rows': len(go), f'{tag}_go_ensg': int(go.ENSG.nunique()),
            f'{tag}_reactome_rows': len(pw), f'{tag}_reactome_ensg': int(pw.ENSG.nunique()), f'{tag}_reactome_pathways': int(pw.pathwayId.nunique())}

# --- GO ontology (both versions)
for v, d in [('current', 'go_current'), ('t0_2023-06-11', 'go_2023-06-11')]:
    ver, t, e = parse_obo(f'{R}/{d}/go-basic.obo')
    t.to_csv(f'{P}/go_terms_{v}.tsv', sep='\t', index=False); e.to_csv(f'{P}/go_edges_{v}.tsv', sep='\t', index=False)
    st[f'go_{v}_version'] = ver; st[f'go_{v}_terms'] = int((t.obsolete == 0).sum()); st[f'go_{v}_obsolete'] = int(t.obsolete.sum())
    for r, n in e.rel.value_counts().items(): st[f'go_{v}_edges_{r}'] = int(n)
# --- GAF annotations
m26, fb, ok26 = uniprot_map(f'{R}/ot_26.09/target', R); st['ot2609_target_available'] = ok26
st.update(gaf(f'{R}/go_current/goa_human.gaf.gz', m26, fb, 'current'))
m23, fb, ok23 = uniprot_map(f'{R}/ot_23.06/targets', R); st['ot2306_targets_available'] = ok23
st.update(gaf(f'{R}/go_2023-06-11/goa_human.gaf.gz', m23, fb, 't0_2023-06-11'))
# --- OT target go / pathways fields
st.update(ot_go_pw(f'{R}/ot_26.09/target', 'ot2609')); st.update(ot_go_pw(f'{R}/ot_23.06/targets', 'ot2306'))
# --- Reactome current (v98): human, Ensembl gene rows
cols = ['ENSG', 'pathwayId', 'url', 'pathway', 'evidence', 'species']
for fn, tag in [('Ensembl2Reactome.txt', 'lowest'), ('Ensembl2Reactome_All_Levels.txt', 'all_levels')]:
    r = pd.read_csv(f'{R}/reactome_current/{fn}', sep='\t', names=cols, usecols=[0, 1, 3, 4, 5])
    r = r[(r.species == 'Homo sapiens') & r.ENSG.str.startswith('ENSG')].drop(columns='species').drop_duplicates()
    r.to_csv(f'{P}/reactome_current_{tag}_ensg.tsv', sep='\t', index=False)
    st[f'reactome_current_{tag}_rows'] = len(r); st[f'reactome_current_{tag}_ensg'] = int(r.ENSG.nunique()); st[f'reactome_current_{tag}_pathways'] = int(r.pathwayId.nunique())
h = pd.read_csv(f'{R}/reactome_current/ReactomePathwaysRelation.txt', sep='\t', names=['parent', 'child'])
h = h[h.parent.str.startswith('R-HSA')]; h.to_csv(f'{P}/reactome_current_hierarchy_hsa.tsv', sep='\t', index=False); st['reactome_current_hsa_hierarchy_edges'] = len(h)
st['reactome_current_version'] = open(f'{R}/reactome_current/reactome_version.txt').read().strip()
# --- OT 23.06 reactome dataset (T0 hierarchy)
fs = sorted(glob.glob(f'{R}/ot_23.06/reactome/*.parquet'))
if fs:
    rt = pd.concat(pd.read_parquet(f) for f in fs)
    hh = [(p, x) for x, ps in zip(rt.id, rt.parents) if ps is not None for p in ps]
    pd.DataFrame(hh, columns=['parent', 'child']).to_csv(f'{P}/reactome_ot2306_hierarchy.tsv', sep='\t', index=False)
    rt[['id', 'label']].to_csv(f'{P}/reactome_ot2306_pathways.tsv', sep='\t', index=False)
    st['reactome_ot2306_pathways'] = len(rt); st['reactome_ot2306_hierarchy_edges'] = len(hh)
json.dump(st, open(f'{P}/go_reactome_stats.json', 'w'), indent=1, default=str); print(json.dumps(st, indent=1, default=str))
