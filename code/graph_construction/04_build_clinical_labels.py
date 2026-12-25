"""
Builds the clinical target labels from Open Targets known-drug records: the clinical development
phase reached for each disease-target pair and the date it was first reported. Labels are defined by
first reported clinical dates, not by the database release in which a pair appears, because curation
and reporting delays mean the two differ.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import sys, json, numpy as np, pandas as pd
R = sys.argv[1]; P = f'{R}/proc'; T0DATE = pd.Timestamp('2023-06-01'); st = {}
RANK = {'APPROVAL': 6, 'PREAPPROVAL': 5, 'PHASE_3': 5, 'PHASE_4': 6, 'PHASE_2_3': 4, 'PHASE_2': 4, 'PHASE_1_2': 3, 'PHASE_1': 3,
        'EARLY_PHASE_1': 2, 'IND': 1, 'PRECLINICAL': 1, 'UNKNOWN': 0, 'WITHDRAWAL': 0}
PH = {4.0: 6, 3.0: 5, 2.0: 4, 1.0: 3, 0.5: 2}
# ---------- T0 (23.06)
ind = pd.read_parquet(f'{R}/ot_23.06/indication', columns=['id', 'indications']).explode('indications').dropna()
ind = pd.DataFrame({'drugId': ind.id.values, 'diseaseId': ind.indications.map(lambda x: x['disease']).values,
                    'phase': ind.indications.map(lambda x: x['maxPhaseForIndication']).values})
st['t0_indication_rows'] = len(ind); st['t0_indication_phase_values'] = {str(k): int(v) for k, v in ind.phase.value_counts().items()}
ind['r'] = ind.phase.map(PH).fillna(0)
moa = pd.read_parquet(f'{R}/ot_23.06/mechanismOfAction', columns=['chemblIds', 'targets', 'targetType'])
st['t0_moa_targetType'] = {str(k): int(v) for k, v in moa.targetType.value_counts().items()}
mm = moa.explode('chemblIds').explode('targets').dropna(subset=['chemblIds', 'targets'])
d2t0 = mm.rename(columns={'chemblIds': 'drugId', 'targets': 'targetId'})[['drugId', 'targetId', 'targetType']].drop_duplicates()
t0 = ind.merge(d2t0, on='drugId')
t0p = t0.groupby(['diseaseId', 'targetId']).agg(r=('r', 'max'), n_drugs=('drugId', 'nunique'),
        single_protein=('targetType', lambda s: int((s == 'single protein').any()))).reset_index()
st['t0_drugs_with_indication'] = int(ind.drugId.nunique()); st['t0_drugs_with_indication_and_moa'] = int(t0.drugId.nunique())
st['t0_pairs_any'] = len(t0p); st['t0_pairs_ph2p'] = int((t0p.r >= 4).sum()); st['t0_pairs_approved'] = int((t0p.r >= 6).sum())
# crosscheck: knownDrugsAggregated
kd = pd.read_parquet(f'{R}/ot_23.06/knownDrugsAggregated', columns=['drugId', 'targetId', 'diseaseId', 'phase'])
kd['r'] = kd.phase.map(PH).fillna(0); kdp = kd.groupby(['diseaseId', 'targetId']).r.max()
a = t0p.set_index(['diseaseId', 'targetId']).r
j = pd.concat([a.rename('ind_moa'), kdp.rename('kda')], axis=1)
st['t0_crosscheck_pairs_ph2p_ind_moa'] = int((j.ind_moa >= 4).sum()); st['t0_crosscheck_pairs_ph2p_kda'] = int((j.kda >= 4).sum())
st['t0_crosscheck_ph2p_both'] = int(((j.ind_moa >= 4) & (j.kda >= 4)).sum())
st['t0_crosscheck_ph2p_only_ind_moa'] = int(((j.ind_moa >= 4) & ~(j.kda >= 4)).sum())
st['t0_crosscheck_ph2p_only_kda'] = int((~(j.ind_moa >= 4) & (j.kda >= 4)).sum())
st['t0_crosscheck_rank_disagree_when_both_present'] = int((j.dropna().ind_moa != j.dropna().kda).sum())
# map T0 disease ids -> 26.09 namespace
idm = pd.read_csv(f'{P}/disease_idmap_ot2306_to_ot2609.tsv', sep='\t')
idm = idm[idm.rule != 'unmapped'][['old_id', 'new_id', 'rule', 'semantic_flag']]
t0m = t0p.merge(idm, left_on='diseaseId', right_on='old_id', how='left')
st['t0_ph2p_pairs_disease_unmapped'] = int(t0m[(t0m.r >= 4) & t0m.new_id.isna()][['diseaseId', 'targetId']].drop_duplicates().shape[0])
st['t0_ph2p_pairs_disease_id_changed'] = int(t0m[(t0m.r >= 4) & t0m.new_id.notna() & (t0m.new_id != t0m.diseaseId)][['diseaseId', 'targetId']].drop_duplicates().shape[0])
st['t0_ph2p_pairs_disease_semantic_flag'] = int(t0m[(t0m.r >= 4) & (t0m.semantic_flag == 1)][['diseaseId', 'targetId']].drop_duplicates().shape[0])
t0m = t0m.rename(columns={'diseaseId': 'diseaseId_2306', 'new_id': 'diseaseId_2609', 'r': 'rank'})
t0m.to_csv(f'{P}/t0_ot2306_clinical_pairs.tsv.gz', sep='\t', index=False, compression='gzip')
# ---------- T1 (26.09)
ci = pd.read_parquet(f'{R}/ot_26.09/clinical_indication', columns=['diseaseId', 'drugId', 'maxClinicalStage', 'clinicalReportIds'])
ci['r'] = ci.maxClinicalStage.map(RANK).fillna(0)
moa1 = pd.read_parquet(f'{R}/ot_26.09/drug_mechanism_of_action', columns=['chemblIds', 'targets', 'targetType'])
m1 = moa1.explode('chemblIds').explode('targets').dropna(subset=['chemblIds', 'targets'])
d2t1 = m1.rename(columns={'chemblIds': 'drugId', 'targets': 'targetId'})[['drugId', 'targetId', 'targetType']].drop_duplicates()
st['t0_vs_t1_moa_drug_target_links'] = [len(d2t0), len(d2t1)]
st['t0_vs_t1_moa_drugs'] = [int(d2t0.drugId.nunique()), int(d2t1.drugId.nunique())]
# report dates
rep = pd.read_parquet(f'{R}/ot_26.09_extra/clinical_report/00000000.parquet', columns=['id', 'clinicalStage', 'source', 'trialStartDate', 'year'])
rep['date'] = pd.to_datetime(rep.trialStartDate, errors='coerce')
rep.loc[rep.date.isna() & rep.year.notna(), 'date'] = pd.to_datetime(rep.year.dropna().astype(int).astype(str) + '-12-31', errors='coerce')
rep['rr'] = rep.clinicalStage.map(RANK).fillna(0)
st['t1_reports'] = len(rep); st['t1_reports_with_date'] = int(rep.date.notna().sum())
ce = ci[['diseaseId', 'drugId', 'clinicalReportIds']].explode('clinicalReportIds').merge(rep, left_on='clinicalReportIds', right_on='id', how='left')
ce2 = ce[ce.rr >= 4]
dd = ce2.groupby(['diseaseId', 'drugId']).agg(first_ph2p_date=('date', 'min'),
        ph2p_sources=('source', lambda s: ';'.join(sorted(set(s.dropna()))))).reset_index()
t1 = ci.merge(d2t1, on='drugId').merge(dd, on=['diseaseId', 'drugId'], how='left')
t1p = t1.groupby(['diseaseId', 'targetId']).agg(r=('r', 'max'), n_drugs=('drugId', 'nunique'), first_ph2p_date=('first_ph2p_date', 'min'),
        ph2p_sources=('ph2p_sources', lambda s: ';'.join(sorted(set(';'.join(s.dropna()).split(';')) - {''}))),
        single_protein=('targetType', lambda s: int((s == 'single protein').any()))).reset_index()
st['t1_pairs_any'] = len(t1p); st['t1_pairs_ph2p'] = int((t1p.r >= 4).sum()); st['t1_pairs_approved'] = int((t1p.r >= 6).sum())
# ---------- T1-new census (26.09 namespace)
t0set = set(map(tuple, t0m[(t0m['rank'] >= 4) & t0m.diseaseId_2609.notna()][['diseaseId_2609', 'targetId']].values))
t0dis = set(t0m.diseaseId_2609.dropna())
dis = pd.read_parquet(f'{R}/ot_26.09/disease', columns=['id', 'therapeuticAreas'])
neu = set(dis[dis.therapeuticAreas.apply(lambda x: x is not None and 'MONDO_0005071' in list(x))].id)
t1n = t1p[t1p.r >= 4].copy()
t1n['in_t0_ph2p'] = [(d, t) in t0set for d, t in zip(t1n.diseaseId, t1n.targetId)]
t1n['disease_known_at_t0'] = t1n.diseaseId.isin(t0dis)
t1n['neuro'] = t1n.diseaseId.isin(neu)
t1n['date_class'] = np.where(t1n.first_ph2p_date.isna(), 'no_dated_ph2p_report',
                     np.where(t1n.first_ph2p_date < T0DATE, 'pre_T0', 'post_T0'))
t1n.to_csv(f'{P}/t1_ot2609_ph2p_pairs_vs_t0.tsv.gz', sep='\t', index=False, compression='gzip')
for scope, s in [('all', t1n), ('neuro', t1n[t1n.neuro])]:
    new = s[~s.in_t0_ph2p]
    st[f'census_{scope}_t1_ph2p'] = len(s); st[f'census_{scope}_t1_ph2p_also_t0'] = int(s.in_t0_ph2p.sum())
    st[f'census_{scope}_new'] = len(new); st[f'census_{scope}_new_disease_known_at_t0'] = int(new.disease_known_at_t0.sum())
    for k, v in new[new.disease_known_at_t0].date_class.value_counts().items(): st[f'census_{scope}_new_knowndis_{k}'] = int(v)
    nk = new[new.disease_known_at_t0 & (new.date_class == 'pre_T0')]
    st[f'census_{scope}_new_knowndis_preT0_top_sources'] = pd.Series(';'.join(nk.ph2p_sources).split(';')).value_counts().head(6).to_dict()
# T0 ph2+ pairs that vanish at T1 (semantic / source drift in the other direction)
t1set = set(map(tuple, t1p[t1p.r >= 4][['diseaseId', 'targetId']].values))
gone = [p for p in t0set if p not in t1set]
st['t0_ph2p_pairs_mapped'] = len(t0set); st['t0_ph2p_pairs_not_ph2p_at_t1'] = len(gone)
t1any = t1p.set_index(['diseaseId', 'targetId']).r.to_dict()
st['t0_ph2p_not_ph2p_at_t1_by_t1rank'] = pd.Series([t1any.get(p, -1) for p in gone]).value_counts().sort_index().rename(lambda x: f'r{x}').to_dict()
json.dump(st, open(f'{P}/clinical_t0_t1_stats.json', 'w'), indent=1, default=str); print(json.dumps(st, indent=1, default=str))
