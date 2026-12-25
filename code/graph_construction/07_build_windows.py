"""
Assembles one complete input window: the biological graph at the input date, the disease-associated
seed proteins, the disease-specific protein features, the evaluation candidate masks and the positive
and excluded label sets. Produces the context object consumed by training and evaluation.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import sys, os, json, numpy as np, pandas as pd
from collections import defaultdict, deque
R, W = sys.argv[1], sys.argv[2]; P = f'{R}/proc'; O = f'{P}/neuro_{W}'; os.makedirs(O, exist_ok=True)
CFG = {'val': dict(rel='21.06', tag='2106', ta='2021-06-01', tb='2023-06-01', string='v11.5', go='t1m_2021-06-16',
                   go_ot='go_ot_ot2106_ensg.tsv.gz', rx='reactome_ot_ot2106_ensg.tsv', rxh='reactome_ot2106_hierarchy.tsv',
                   ensp='string_v11.5_ensp2ensg.tsv'),
       'test': dict(rel='23.06', tag='2306', ta='2023-06-01', tb='2026-10-01', string='v12', go='t0_2023-06-11',
                    go_ot='go_ot_ot2306_ensg.tsv.gz', rx='reactome_ot_ot2306_ensg.tsv', rxh='reactome_ot2306_hierarchy.tsv',
                    ensp='string_ensp2ensg.tsv')}[W]
TA, TB = pd.Timestamp(CFG['ta']), pd.Timestamp(CFG['tb'])
RANK = {'APPROVAL': 6, 'PREAPPROVAL': 5, 'PHASE_3': 5, 'PHASE_4': 6, 'PHASE_2_3': 4, 'PHASE_2': 4, 'PHASE_1_2': 3, 'PHASE_1': 3,
        'EARLY_PHASE_1': 2, 'IND': 1, 'PRECLINICAL': 1, 'UNKNOWN': 0, 'WITHDRAWAL': 0}
PH = {4: 6, 3: 5, 2: 4, 1: 3, 0.5: 2}   # 21.06 phase 0 -> 0 (ChEMBL 28 has no 0.5)
DRUG_SRC = {'chembl', 'known_drug', 'clinical_precedence'}
CORE = {'AD': ['MONDO_0004975'], 'PD': ['MONDO_0005180'], 'MS': ['MONDO_0005314', 'MONDO_0000450', 'MONDO_0000451', 'MONDO_0005284', 'EFO_0803536'],
        'ALS': ['MONDO_0004976'], 'EPI': ['MONDO_0005027'], 'HD': ['MONDO_0007739']}
L = lambda v: [] if v is None else list(v)
st = dict(window=W, input_release=CFG['rel'], window_start=CFG['ta'], window_end_exclusive=CFG['tb'], string=CFG['string'], go=CFG['go'])
rel_dir = f'{R}/ot_{CFG["rel"]}'

# ---------------- disease maps / ontologies
idm = pd.read_csv(f'{P}/disease_idmap_ot{CFG["tag"]}_to_ot2609.tsv', sep='\t').dropna(subset=['new_id'])
in2new = idm.groupby('old_id').new_id.agg(set).to_dict()
new2in = idm.groupby('new_id').old_id.agg(set).to_dict()
d26 = pd.read_parquet(f'{R}/ot_26.09/disease', columns=['id', 'name', 'ancestors', 'descendants', 'therapeuticAreas'])
rel26 = {i: set(L(a)) | set(L(d)) for i, a, d in zip(d26.id, d26.ancestors, d26.descendants)}
desc26 = {i: set(L(d)) for i, d in zip(d26.id, d26.descendants)}
neuro26 = {i for i, ta in zip(d26.id, d26.therapeuticAreas) if 'MONDO_0005071' in L(ta)}
name26 = dict(zip(d26.id, d26.name))
din = pd.read_parquet(f'{rel_dir}/diseases', columns=['id', 'ancestors', 'descendants'])
relin = {i: set(L(a)) | set(L(d)) for i, a, d in zip(din.id, din.ancestors, din.descendants)}
core_of = {}
for k, roots in CORE.items():
    for r in roots:
        for x in {r} | desc26.get(r, set()): core_of.setdefault(x, k)

# ---------------- input-time clinical pairs
ind = pd.read_parquet(f'{rel_dir}/indication', columns=['id', 'indications']).explode('indications').dropna()
ind = pd.DataFrame({'drugId': ind.id.values, 'd_in': ind.indications.map(lambda x: x['disease']).values,
                    'phase': ind.indications.map(lambda x: x['maxPhaseForIndication']).values})
ind['r'] = ind.phase.astype(float).map(PH).fillna(0)
moa = pd.read_parquet(f'{rel_dir}/mechanismOfAction', columns=['chemblIds', 'targets'])
mm = moa.explode('chemblIds').explode('targets').dropna().rename(columns={'chemblIds': 'drugId', 'targets': 'targetId'}).drop_duplicates()
im = ind.merge(mm, on='drugId').groupby(['d_in', 'targetId']).r.max().rename('rank_ind_moa')
kd = pd.read_parquet(f'{rel_dir}/knownDrugsAggregated', columns=['targetId', 'diseaseId', 'phase'])
kd['r'] = kd.phase.astype(float).map(PH).fillna(0)
kd = kd.rename(columns={'diseaseId': 'd_in'}).groupby(['d_in', 'targetId']).r.max().rename('rank_kda')
inp = pd.concat([im, kd], axis=1).reset_index()
inp['rank_any'] = inp[['rank_ind_moa', 'rank_kda']].max(axis=1)
st['input_pairs_ind_moa_ph2p'] = int((inp.rank_ind_moa >= 4).sum()); st['input_pairs_kda_ph2p'] = int((inp.rank_kda >= 4).sum())
st['input_pairs_union_ph2p'] = int((inp.rank_any >= 4).sum())
# map to 26.09
inp['d26'] = inp.d_in.map(lambda x: sorted(in2new.get(x, [])))
inp_m = inp.explode('d26')
st['input_pairs_union_ph2p_disease_unmapped'] = int(((inp.rank_any >= 4) & (inp.d26.str.len() == 0)).sum())
inp_m.to_parquet(f'{O}/input_clinical_pairs.parquet', index=False)   # training labels: rank_ind_moa>=4 (primary)
ph2_in_by_dis = inp[inp.rank_any >= 4].groupby('d_in').targetId.agg(set).to_dict()          # input namespace
ph2_26_by_dis = inp_m[(inp_m.rank_any >= 4) & inp_m.d26.notna()].groupby('d26').targetId.agg(set).to_dict()
appr_in_by_dis = inp[inp.rank_any >= 6].groupby('d_in').targetId.agg(set).to_dict()
appr_26_by_dis = inp_m[(inp_m.rank_any >= 6) & inp_m.d26.notna()].groupby('d26').targetId.agg(set).to_dict()
ph2_targets_any = set(inp[inp.rank_any >= 4].targetId)
any_pair26 = set(map(tuple, inp_m[inp_m.d26.notna()][['d26', 'targetId']].values))
appr_pair26 = set(map(tuple, inp_m[(inp_m.rank_any >= 6) & inp_m.d26.notna()][['d26', 'targetId']].values))
st['input_ph2p_targets_any_disease'] = len(ph2_targets_any)


def excl(d, by26, byin):
    """Proteins that must be excluded from the candidate set of disease d.

    A protein is excluded if it is already an established target of d, or of any disease that is an
    ontological relative of d, in either the current or the input-date release. Relatives are
    included because a target of a parent or child term is not a new discovery for d, and both
    releases are used because a disease identifier can be renamed or split between them.
    """
    s = set()
    for x in {d} | rel26.get(d, set()): s |= by26.get(x, set())
    for i in new2in.get(d, ()):
        for x in {i} | relin.get(i, set()): s |= byin.get(x, set())
    return s


# ---------------- T1 (26.09) ph2+ pairs with report dates
ci = pd.read_parquet(f'{R}/ot_26.09/clinical_indication', columns=['diseaseId', 'drugId', 'maxClinicalStage', 'clinicalReportIds'])
ci['r'] = ci.maxClinicalStage.map(RANK).fillna(0)
m1 = pd.read_parquet(f'{R}/ot_26.09/drug_mechanism_of_action', columns=['chemblIds', 'targets'])
m1 = m1.explode('chemblIds').explode('targets').dropna().rename(columns={'chemblIds': 'drugId', 'targets': 'targetId'}).drop_duplicates()
rep = pd.read_parquet(f'{R}/ot_26.09_extra/clinical_report/00000000.parquet', columns=['id', 'clinicalStage', 'source', 'trialStartDate', 'year'])
rep['date'] = pd.to_datetime(rep.trialStartDate, errors='coerce'); rep['prec'] = np.where(rep.date.notna(), 'day', None)
yo = rep.date.isna() & rep.year.notna()
rep.loc[yo, 'date'] = pd.to_datetime(rep.year[yo].astype(int).astype(str) + '-12-31', errors='coerce'); rep.loc[yo, 'prec'] = 'year'
rep['rr'] = rep.clinicalStage.map(RANK).fillna(0)
ce = ci[['diseaseId', 'drugId', 'clinicalReportIds']].explode('clinicalReportIds').merge(rep, left_on='clinicalReportIds', right_on='id')
ce = ce.merge(m1, on='drugId')


def first_report(ce, minrank):
    """First clinical report per disease-target pair at or above a given clinical stage.

    Reports are sorted by date, so the first row is the earliest one and its date is what decides
    whether a pair is known at the input date or counts as a later positive. The date precision and
    source are carried through, because some records give only a year.
    """
    x = ce[(ce.rr >= minrank) & ce.date.notna()].sort_values('date')
    f = x.groupby(['diseaseId', 'targetId']).agg(first_date=('date', 'first'), first_stage=('clinicalStage', 'first'),
                                                 date_precision=('prec', 'first'), first_source=('source', 'first'),
                                                 n_reports=('clinicalReportIds', 'nunique')).reset_index()
    return f


fp = first_report(ce, 4)
t1 = ci.merge(m1, on='drugId').groupby(['diseaseId', 'targetId']).agg(t1_max_rank=('r', 'max'), n_drugs=('drugId', 'nunique')).reset_index()
t1 = t1[t1.t1_max_rank >= 4].merge(fp, on=['diseaseId', 'targetId'], how='left')
# label-quality flags: undated ph2+ reports (true first date unknown, may be earlier) and multi-target drugs
und = ce[(ce.rr >= 4) & ce.date.isna()].groupby(['diseaseId', 'targetId']).clinicalReportIds.nunique().rename('n_undated_ph2p_reports')
ntg = m1.groupby('drugId').targetId.nunique()
ph2drug = ci[ci.r >= 4].merge(m1, on='drugId'); ph2drug['drug_ntargets'] = ph2drug.drugId.map(ntg)
mdt = ph2drug.groupby(['diseaseId', 'targetId']).drug_ntargets.min().rename('min_drug_ntargets')
t1 = t1.merge(und, on=['diseaseId', 'targetId'], how='left').merge(mdt, on=['diseaseId', 'targetId'], how='left')
t1['n_undated_ph2p_reports'] = t1.n_undated_ph2p_reports.fillna(0).astype(int)
t1['clean'] = (t1.date_precision == 'day') & (t1.n_undated_ph2p_reports == 0) & (t1.min_drug_ntargets <= 5)
inv = {v: k for k, v in RANK.items() if k not in ('PHASE_4', 'PREAPPROVAL', 'PHASE_2_3', 'PHASE_1_2', 'IND')}
t1['t1_max_stage'] = t1.t1_max_rank.map(inv)
st['t1_ph2p_pairs'] = len(t1); st['t1_ph2p_pairs_undated'] = int(t1.first_date.isna().sum())
# classify
cache = {}
def E(d):
    """Cached excl() over phase II or later targets."""
    if d not in cache: cache[d] = excl(d, ph2_26_by_dis, ph2_in_by_dis)
    return cache[d]
t1['related_ph2p_at_input'] = [t in E(d) for d, t in zip(t1.diseaseId, t1.targetId)]
t1['pair_present_at_input'] = [(d, t) in any_pair26 for d, t in zip(t1.diseaseId, t1.targetId)]
win = (t1.first_date >= TA) & (t1.first_date < TB)
t1['reason'] = np.select([t1.first_date.isna(), t1.first_date < TA, t1.first_date >= TB, t1.related_ph2p_at_input, t1.pair_present_at_input],
                         ['undated', 'pre_window_dated', 'post_window', 'related_ph2p_at_input', 'pair_present_at_input_lower_phase'], 'strict_new')
t1['disease_known_at_input'] = t1.diseaseId.isin(new2in)
t1['input_disease_ids'] = t1.diseaseId.map(lambda d: ';'.join(sorted(new2in.get(d, []))))
t1['tierA'] = ~t1.targetId.isin(ph2_targets_any)
t1['neuro'] = t1.diseaseId.isin(neuro26); t1['core'] = t1.diseaseId.map(core_of)
t1['disease_name'] = t1.diseaseId.map(name26)
cols = ['diseaseId', 'disease_name', 'input_disease_ids', 'disease_known_at_input', 'targetId', 'first_date', 'date_precision', 'first_stage',
        'first_source', 'n_reports', 'n_undated_ph2p_reports', 'min_drug_ntargets', 'clean', 't1_max_stage', 't1_max_rank', 'n_drugs', 'tierA', 'neuro', 'core']
lab = t1[t1.reason == 'strict_new'][cols].rename(columns={'diseaseId': 'disease_2609', 'first_date': 'first_ph2p_date', 'first_stage': 'first_ph2p_stage'})
lab.to_parquet(f'{O}/labels_strict.parquet', index=False)
t1[t1.reason != 'strict_new'][['diseaseId', 'targetId', 'reason', 'first_date', 't1_max_rank', 'neuro']].rename(columns={'diseaseId': 'disease_2609'}).to_parquet(f'{O}/ambiguous_t1_ph2p.parquet', index=False)
lab[lab.t1_max_rank >= 6].to_parquet(f'{O}/labels_approved_subset.parquet', index=False)
# approval-new
fa = first_report(ce, 6)
ta1 = t1[t1.t1_max_rank >= 6][['diseaseId', 'targetId']].merge(fa, on=['diseaseId', 'targetId'], how='left')
cacheA = {}
def EA(d):
    """Cached excl() over approved targets."""
    if d not in cacheA: cacheA[d] = excl(d, appr_26_by_dis, appr_in_by_dis)
    return cacheA[d]
ok = (ta1.first_date >= TA) & (ta1.first_date < TB) & ~pd.Series([t in EA(d) for d, t in zip(ta1.diseaseId, ta1.targetId)], index=ta1.index) \
     & ~pd.Series([(d, t) in appr_pair26 for d, t in zip(ta1.diseaseId, ta1.targetId)], index=ta1.index)
an = ta1[ok].rename(columns={'diseaseId': 'disease_2609', 'first_date': 'first_approval_date'})
an['tierA'] = ~an.targetId.isin(ph2_targets_any); an['neuro'] = an.disease_2609.isin(neuro26); an['core'] = an.disease_2609.map(core_of)
an.to_parquet(f'{O}/labels_approval_new.parquet', index=False)
st['t1_approved_pairs'] = len(ta1); st['t1_approved_pairs_no_dated_approval_report'] = int(ta1.first_date.isna().sum())

# ---------------- seeds (input-time association, non-drug sources)
a = pd.read_parquet(f'{rel_dir}/associationByDatasourceDirect', columns=['datatypeId', 'datasourceId', 'diseaseId', 'targetId', 'score'])
st['assoc_datasources'] = sorted(a.datasourceId.unique())
a = a[~a.datasourceId.isin(DRUG_SRC) & (a.datatypeId != 'known_drug')]
a['lit'] = (a.datasourceId == 'europepmc').astype(int); a['genetics'] = (a.datatypeId == 'genetic_association').astype(int)
a = a.rename(columns={'diseaseId': 'd_in'}); a['d26'] = a.d_in.map(lambda x: sorted(in2new.get(x, [])))
a = a.explode('d26').dropna(subset=['d26'])
a.to_parquet(f'{O}/seeds_long.parquet', index=False)

# ---------------- STRING / GO / Reactome of that time
sv = CFG['string']
for k in ['combined700', 'combined700_notm', 'physical700', 'all']:
    e = pd.read_csv(f'{P}/string_{sv}_{k}_ensg.tsv.gz', sep='\t'); e.to_parquet(f'{O}/ppi_{k}.parquet', index=False)
    st[f'ppi_{k}_edges'] = len(e)
    if k == 'combined700': e700 = e
genes = pd.read_csv(f'{P}/{CFG["ensp"]}', sep='\t').dropna(subset=['ENSG']).ENSG.drop_duplicates().sort_values().reset_index(drop=True)
genes.to_frame('ENSG').to_parquet(f'{O}/genes.parquet', index=False); G = set(genes); st['string_genes'] = len(G)
pd.read_csv(f'{P}/go_terms_{CFG["go"]}.tsv', sep='\t').to_parquet(f'{O}/go_terms.parquet', index=False)
ge = pd.read_csv(f'{P}/go_edges_{CFG["go"]}.tsv', sep='\t'); ge = ge[ge.rel.isin(['is_a', 'part_of', 'regulates', 'positively_regulates', 'negatively_regulates'])]
ge.to_parquet(f'{O}/go_edges.parquet', index=False); st['go_edges'] = {k: int(v) for k, v in ge.rel.value_counts().items()}
ga = pd.read_csv(f'{P}/go_annot_{CFG["go"]}_ensg.tsv.gz', sep='\t'); ga.to_parquet(f'{O}/go_annot_gaf.parquet', index=False)
st['go_annot_gaf_rows'] = len(ga); st['go_annot_gaf_genes'] = int(ga.ENSG.nunique())
pd.read_csv(f'{P}/{CFG["go_ot"]}', sep='\t').to_parquet(f'{O}/go_annot_ot.parquet', index=False)
rx = pd.read_csv(f'{P}/{CFG["rx"]}', sep='\t'); rx.to_parquet(f'{O}/reactome_members.parquet', index=False)
rh = pd.read_csv(f'{P}/{CFG["rxh"]}', sep='\t'); rh.to_parquet(f'{O}/reactome_hierarchy.parquet', index=False)
st['reactome_genes'] = int(rx.ENSG.nunique()); st['reactome_pathways'] = int(rx.pathwayId.nunique()); st['reactome_hier_edges'] = len(rh)

# ---------------- per-disease table + exclusion
train = inp_m[(inp_m.rank_ind_moa >= 4) & inp_m.d26.notna()].groupby('d26').targetId.nunique()
dis_univ = sorted(set(train.index) | set(lab.disease_2609) | set(a.d26))
ex_rows = []
for d in dis_univ:
    for t in E(d): ex_rows.append((d, t))
ex = pd.DataFrame(ex_rows, columns=['disease_2609', 'targetId']); ex.to_parquet(f'{O}/exclusion.parquet', index=False)
SV = {'nodrug_nolit': a[a.lit == 0], 'nodrug_lit': a, 'genetics': a[a.genetics == 1]}
seedsets = {k: v.groupby('d26').targetId.agg(set).to_dict() for k, v in SV.items()}
npos = lab.groupby('disease_2609').size(); nposC = lab[lab.clean].groupby('disease_2609').size(); nposA = lab[lab.tierA].groupby('disease_2609').size()
D = pd.DataFrame({'disease_2609': dis_univ})
D['name'] = D.disease_2609.map(name26); D['input_ids'] = D.disease_2609.map(lambda d: ';'.join(sorted(new2in.get(d, []))))
D['neuro'] = D.disease_2609.isin(neuro26); D['core'] = D.disease_2609.map(core_of)
D['n_train_ph2p'] = D.disease_2609.map(train).fillna(0).astype(int)
D['n_strict_pos'] = D.disease_2609.map(npos).fillna(0).astype(int); D['n_strict_pos_clean'] = D.disease_2609.map(nposC).fillna(0).astype(int); D['n_strict_pos_tierA'] = D.disease_2609.map(nposA).fillna(0).astype(int)
for k in SV: D[f'n_seeds_{k}'] = D.disease_2609.map(lambda d: len(seedsets[k].get(d, ())))
D['n_excluded'] = D.disease_2609.map(lambda d: len(E(d)))
D['eligible_train'] = D.n_train_ph2p >= 5; D['eligible_eval'] = D.n_strict_pos >= 1
D.to_parquet(f'{O}/diseases.parquet', index=False)

# ---------------- reachability of strict-new positives in STRING (combined700) + hop distance from default seeds
idx = {g: i for i, g in enumerate(sorted(set(e700.ENSG1) | set(e700.ENSG2)))}
adj = defaultdict(list)
for x, y in zip(e700.ENSG1.map(idx), e700.ENSG2.map(idx)): adj[x].append(y); adj[y].append(x)
def hops(seeds, targets, maxh=6):
    """Shortest number of interaction hops from any seed protein to each target.

    Breadth-first search from all seeds at once, stopping at maxh. Returns {target: hops} with None
    for a target that is unreachable, or for every target if the disease has no seed in the graph.
    Used to report how far the positives lie from the evidence the model is given.
    """
    s = [idx[g] for g in seeds if g in idx]
    if not s: return {t: None for t in targets}
    dist = {i: 0 for i in s}; q = deque(s)
    while q:
        u = q.popleft()
        if dist[u] >= maxh: continue
        for v in adj[u]:
            if v not in dist: dist[v] = dist[u] + 1; q.append(v)
    return {t: dist.get(idx.get(t, -1)) for t in targets}
rows = []
for d, gdf in lab.groupby('disease_2609'):
    sd = seedsets['nodrug_nolit'].get(d, set()); h = hops(sd, list(gdf.targetId))
    for t in gdf.targetId:
        rows.append((d, t, t in G, t in idx, t in sd, t in seedsets['nodrug_lit'].get(d, set()), t in seedsets['genetics'].get(d, set()), h[t]))
rc = pd.DataFrame(rows, columns=['disease_2609', 'targetId', 'in_string', 'in_combined700', 'is_seed_nolit', 'is_seed_lit', 'is_seed_genetics', 'hop_from_seed_c700'])
rc.to_parquet(f'{O}/labels_strict_reachability.parquet', index=False)


# ---------------- COUNTS (no metrics)
def cnt(lb, rcx, Dx, scope):
    """Count every label, eligibility and reachability statistic reported for one window.

    `scope` prefixes each key so that the same counts can be produced for all diseases and for the
    neurological subset from one function.
    """
    s = {}
    s[f'{scope}_strict_pos_pairs'] = len(lb); s[f'{scope}_strict_pos_diseases'] = int(lb.disease_2609.nunique())
    s[f'{scope}_strict_pos_tierA'] = int(lb.tierA.sum()); s[f'{scope}_strict_pos_targets'] = int(lb.targetId.nunique())
    s[f'{scope}_strict_pos_date_year_only'] = int((lb.date_precision == 'year').sum())
    s[f'{scope}_strict_pos_with_undated_ph2p_report'] = int((lb.n_undated_ph2p_reports > 0).sum())
    s[f'{scope}_strict_pos_min_drug_ntargets_gt5'] = int((lb.min_drug_ntargets > 5).sum())
    s[f'{scope}_strict_pos_clean'] = int(lb.clean.sum()); s[f'{scope}_strict_pos_clean_diseases'] = int(lb[lb.clean].disease_2609.nunique())
    s[f'{scope}_strict_pos_clean_tierA'] = int((lb.clean & lb.tierA).sum())
    s[f'{scope}_diseases_eligible_both_clean'] = int((Dx.eligible_train & (Dx.n_strict_pos_clean >= 1)).sum())
    s[f'{scope}_strict_pos_disease_known_at_input'] = int(lb.disease_known_at_input.sum())
    s[f'{scope}_diseases_eligible_train'] = int(Dx.eligible_train.sum()); s[f'{scope}_diseases_eligible_eval'] = int(Dx.eligible_eval.sum())
    s[f'{scope}_diseases_eligible_both'] = int((Dx.eligible_train & Dx.eligible_eval).sum())
    s[f'{scope}_strict_pos_in_eligible_both'] = int(Dx[Dx.eligible_train & Dx.eligible_eval].n_strict_pos.sum())
    s[f'{scope}_reach_in_string'] = int(rcx.in_string.sum()); s[f'{scope}_reach_in_c700'] = int(rcx.in_combined700.sum())
    s[f'{scope}_pos_is_seed_nolit'] = int(rcx.is_seed_nolit.sum()); s[f'{scope}_pos_is_seed_lit'] = int(rcx.is_seed_lit.sum())
    s[f'{scope}_pos_is_seed_genetics'] = int(rcx.is_seed_genetics.sum())
    h = rcx.hop_from_seed_c700
    for k in [1, 2, 3]: s[f'{scope}_pos_within_{k}hop_of_seed_c700'] = int(((h >= 1) & (h <= k)).sum())
    s[f'{scope}_pos_c700_reachable_from_seed_any_hop'] = int(h.notna().sum())
    return s
neu_lab = lab[lab.neuro]; neu_D = D[D.neuro]
st.update(cnt(lab, rc, D, 'all')); st.update(cnt(neu_lab, rc[rc.disease_2609.isin(neuro26)], neu_D, 'neuro'))
st['neuro_strict_pos_reasons_breakdown_t1ph2p'] = {k: int(v) for k, v in t1[t1.neuro].reason.value_counts().items()}
st['all_strict_pos_reasons_breakdown_t1ph2p'] = {k: int(v) for k, v in t1.reason.value_counts().items()}
st['approved_subset_all'] = int((lab.t1_max_rank >= 6).sum()); st['approved_subset_neuro'] = int((neu_lab.t1_max_rank >= 6).sum())
st['approval_new_all'] = len(an); st['approval_new_neuro'] = int(an.neuro.sum())
for k in CORE:
    lk = lab[lab.core == k]; Dk = D[D.core == k]; exact = lab[lab.disease_2609.isin(CORE[k])]
    rk = rc[rc.disease_2609.isin(set(lk.disease_2609))]
    st[f'core_{k}'] = dict(pos_exact_root=len(exact), pos_incl_descendants=len(lk), pos_tierA_incl_desc=int(lk.tierA.sum()), pos_clean_incl_desc=int(lk.clean.sum()),
                           diseases_with_pos=int(lk.disease_2609.nunique()),
                           train_ph2p_root=int(D[D.disease_2609.isin(CORE[k])].n_train_ph2p.sum()),
                           seeds_nolit_root=[int(x) for x in D[D.disease_2609.isin(CORE[k])].n_seeds_nodrug_nolit],
                           seeds_lit_root=[int(x) for x in D[D.disease_2609.isin(CORE[k])].n_seeds_nodrug_lit],
                           seeds_genetics_root=[int(x) for x in D[D.disease_2609.isin(CORE[k])].n_seeds_genetics],
                           pos_in_string=int(rk.in_string.sum()), pos_in_c700=int(rk.in_combined700.sum()),
                           approved_subset=int((lk.t1_max_rank >= 6).sum()))
ne = neu_D[neu_D.eligible_train]
for k in SV: st[f'neuro_eligible_train_seeds_{k}_median'] = float(ne[f'n_seeds_{k}'].median()) if len(ne) else None
for k in SV: st[f'neuro_eligible_train_seeds_{k}_zero'] = int((ne[f'n_seeds_{k}'] == 0).sum())
json.dump(dict(window=W, cfg=CFG, created_by='07_build_windows.py'), open(f'{O}/meta.json', 'w'), indent=1)
json.dump(st, open(f'{O}/counts.json', 'w'), indent=1, default=str)
if W == 'val': print(json.dumps(st, indent=1, default=str))
else: print('test counts written to', f'{O}/counts.json')
