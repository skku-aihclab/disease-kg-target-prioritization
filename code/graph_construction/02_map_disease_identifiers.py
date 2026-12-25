"""
Maps disease identifiers from the input-date Open Targets release to the label release, recording
every candidate link and the rule that produced it (identical identifier, obsolete term, cross
reference, or exact name match). Renamings that change meaning, for example when a new name adds
'measurement' or 'symptom', are flagged so that they can be inspected rather than silently accepted.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import sys, json, difflib, pandas as pd
R = sys.argv[1]
o = pd.read_parquet(f'{R}/ot_23.06/diseases', columns=['id', 'name', 'dbXRefs', 'obsoleteTerms', 'therapeuticAreas'])
n = pd.read_parquet(f'{R}/ot_26.09/disease', columns=['id', 'name', 'dbXRefs', 'obsoleteTerms', 'therapeuticAreas'])
c = lambda x: x.replace(':', '_')
L = lambda v: [] if v is None else list(v)
newids = set(n.id); oldids = set(o.id)
obs, xn = {}, {}
for i, ot, xr in zip(n.id, n.obsoleteTerms, n.dbXRefs):
    for t in L(ot): obs.setdefault(c(t), set()).add(i)
    for t in L(xr): xn.setdefault(c(t), set()).add(i)
nname = dict(zip(n.id, n.name)); byname = {}
for i, nm in zip(n.id, n.name): byname.setdefault(str(nm).lower(), set()).add(i)
# nervous-system therapeutic area: EFO_0000618 in 23.06, MONDO_0005071 in 26.09 (TA ID itself changed)
oneu = {i for i, ta in zip(o.id, o.therapeuticAreas) if 'EFO_0000618' in L(ta)}
nneu = {i for i, ta in zip(n.id, n.therapeuticAreas) if 'MONDO_0005071' in L(ta)}
rows = []
for i, nm, xr in zip(o.id, o.name, o.dbXRefs):
    cand = {}
    if i in newids: cand.setdefault(i, []).append('same')
    for j in obs.get(i, ()): cand.setdefault(j, []).append('obsolete')
    for j in xn.get(i, ()): cand.setdefault(j, []).append('xref_new')
    for t in L(xr):
        if c(t) in newids: cand.setdefault(c(t), []).append('xref_old')
    if not cand:
        for j in byname.get(str(nm).lower(), ()): cand.setdefault(j, []).append('name')
    if not cand:
        rows.append(dict(old_id=i, old_name=nm, new_id=None, new_name=None, rule='unmapped', n_targets=0, name_sim=None, semantic_flag=None, neuro_old=int(i in oneu), neuro_new=None))
        continue
    for j, rs in cand.items():
        a, b = str(nm).lower(), str(nname[j]).lower()
        s = difflib.SequenceMatcher(None, a, b).ratio()
 # flag: renamed AND (dissimilar OR new term is a measurement/phenotype-type term)
        fl = int(a != b and (s < 0.8 or any(w in b and w not in a for w in ('measurement', 'symptom', 'age of onset', 'response'))))
        rows.append(dict(old_id=i, old_name=nm, new_id=j, new_name=nname[j], rule='+'.join(sorted(set(rs))), n_targets=len(cand),
                         name_sim=round(s, 3), semantic_flag=fl, neuro_old=int(i in oneu), neuro_new=int(j in nneu)))
m = pd.DataFrame(rows)
out = f'{R}/proc/disease_idmap_ot2306_to_ot2609.tsv'; m.to_csv(out, sep='\t', index=False)
# primary rule per old id
pr = m.groupby('old_id').rule.agg(lambda s: 'same' if any('same' in r for r in s) else ('obsolete' if any('obsolete' in r for r in s) else s.iloc[0]))
st = dict(old_ids=len(oldids), new_ids=len(newids), shared_ids=len(oldids & newids), new_only_ids=len(newids - oldids),
          old_only_ids=len(oldids - newids))
for k, v in pr.str.split('+').str[0].value_counts().items(): st[f'old_primary_rule_{k}'] = int(v)
st['old_ids_one_to_many'] = int((m.groupby('old_id').new_id.nunique() > 1).sum())
st['old_ids_unmapped'] = int((m.rule == 'unmapped').sum())
st['old_ids_changed_and_semantic_flag'] = int(m[(m.old_id != m.new_id) & (m.semantic_flag == 1)].old_id.nunique())
mn = m[m.neuro_old == 1]
st['neuro_old_ids'] = len(oneu); st['neuro_new_ids'] = len(nneu)
st['neuro_old_mapped_to_nonneuro_new'] = int(mn[mn.neuro_new == 0].old_id.nunique())
st['neuro_old_unmapped'] = int((mn.rule == 'unmapped').sum())
_mapped = set(mn[mn.rule != 'unmapped'].old_id); _same = set(mn[mn.old_id == mn.new_id].old_id)
st['neuro_old_id_changed'] = len(_mapped - _same)
st['neuro_old_semantic_flag_changed'] = int(mn[(mn.old_id != mn.new_id) & (mn.semantic_flag == 1)].old_id.nunique())
json.dump(st, open(f'{R}/proc/disease_idmap_stats.json', 'w'), indent=1)
core = ['MONDO_0004975', 'MONDO_0005180', 'MONDO_0005301', 'EFO_0003929', 'EFO_0008522', 'EFO_0008520', 'EFO_0003840',
        'MONDO_0004976', 'EFO_0000474', 'MONDO_0007739']
m[m.old_id.isin(core)].to_csv(f'{R}/proc/disease_idmap_core.tsv', sep='\t', index=False)
# neuro old ids whose mapping changed ID (for manual review)
mn[(mn.old_id != mn.new_id)].to_csv(f'{R}/proc/disease_idmap_neuro_changed.tsv', sep='\t', index=False)
print(json.dumps(st, indent=1)); print(m[m.old_id.isin(core)].to_string())
