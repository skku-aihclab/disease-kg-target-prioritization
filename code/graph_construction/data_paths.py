"""
Central location of every input resource on disk. The data root comes from NEURO_DATA, or defaults to
<repository>/data. No other file contains a data path.

Paths. The data root is set once in code/graph_construction/data_paths.py. Output locations are read
from the DKG_ROOT, DKG_SCORES, DKG_WORK and DKG_EXPORT environment variables described in README.md,
and fall back to directories under DKG_ROOT when those variables are unset. No path is hard-coded.
"""
import os, glob
import pandas as pd

# Data root. Set NEURO_DATA to the directory holding the downloaded releases, or place them under
# <repository>/data, which is the default. DKG_ROOT overrides where the repository itself is found.
_REPO = os.environ.get('DKG_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.environ.get('NEURO_DATA') or os.path.join(_REPO, 'data')
PROC = f'{DATA}/proc'
OT = {'26.09': f'{DATA}/ot_26.09', '23.06': f'{DATA}/ot_23.06'}
T0_DATE = pd.Timestamp('2023-06-01')   # OT 23.06 release month; used for report-date label checks
STAGE_RANK = {'APPROVAL': 6, 'PREAPPROVAL': 5, 'PHASE_3': 5, 'PHASE_4': 6, 'PHASE_2_3': 4, 'PHASE_2': 4, 'PHASE_1_2': 3,
              'PHASE_1': 3, 'EARLY_PHASE_1': 2, 'IND': 1, 'PRECLINICAL': 1, 'UNKNOWN': 0, 'WITHDRAWAL': 0}
PHASE_RANK_2306 = {4.0: 6, 3.0: 5, 2.0: 4, 1.0: 3, 0.5: 2}   # ChEMBL maxPhaseForIndication -> same rank scale
NEURO_TA = {'26.09': 'MONDO_0005071', '23.06': 'EFO_0000618'}   # nervous system TA ID changed between releases


def _pq(path, columns=None):
    """Read a directory of parquet part files as one DataFrame, raising if the directory is empty."""
    fs = sorted(glob.glob(path + '/*.parquet'))
    if not fs: raise FileNotFoundError(path)
    return pd.concat((pd.read_parquet(f, columns=columns) for f in fs), ignore_index=True)


def ot(release, dataset, columns=None):
    """Raw OT parquet dataset. 26.09 names: disease, target, clinical_indication, drug_mechanism_of_action,
    association_overall_direct, association_by_datasource_direct. 23.06 names: diseases, targets, indication,
    mechanismOfAction, knownDrugsAggregated, associationByDatasourceDirect, associationByOverallDirect,
    evidence_chembl, reactome, go, molecule."""
    if release == '26.09' and dataset == 'clinical_report':
        return _pq(f'{DATA}/ot_26.09_extra/clinical_report', columns)
    return _pq(f'{OT[release]}/{dataset}', columns)


# ---------- PPI
def string_map():
    """STRING ENSP -> ENSG (19,699 proteins, 100% mapped via STRING Ensembl_gene alias)."""
    return pd.read_csv(f'{PROC}/string_ensp2ensg.tsv', sep='\t')


def ppi(kind='combined700'):
    """Undirected ENSG edges (ENSG1<ENSG2). kind: 'combined700' (all channels, combined_score>=700),
    'combined700_notm' (score recomputed without text-mining, >=700), 'physical700', 'all' (every STRING edge, raw scores)."""
    f = {'combined700': 'string_v12_combined700_ensg', 'combined700_notm': 'string_v12_combined700_notm_ensg',
         'physical700': 'string_v12_physical700_ensg', 'all': 'string_v12_all_ensg'}[kind]
    return pd.read_csv(f'{PROC}/{f}.tsv.gz', sep='\t')


def string_raw(name='protein.links.detailed'):
    """Read a raw STRING v12 file. Link files are space separated and the others tab separated."""
    return pd.read_csv(f'{DATA}/string_v12/9606.{name}.v12.0.txt.gz', sep=' ' if 'links' in name else '\t')


# ---------- GO
def go_terms(version='t0'):
    """GO term table of one release, 't0' being the release current at the input date."""
    return pd.read_csv(f'{PROC}/go_terms_{_gov(version)}.tsv', sep='\t')


def go_edges(version='t0', rels=('is_a', 'part_of', 'regulates', 'positively_regulates', 'negatively_regulates')):
    """child -rel-> parent edges from go-basic.obo."""
    e = pd.read_csv(f'{PROC}/go_edges_{_gov(version)}.tsv', sep='\t')
    return e[e.rel.isin(rels)]


def go_annot(version='t0', source='gaf', drop_not=True, drop_evidence=()):
    """Per-gene GO annotations. source='gaf' (GOA human GAF, UniProt->ENSG mapped) or 'ot' (OT target.go field).
    drop_evidence e.g. ('IEA','IPI') for sensitivity analyses."""
    if source == 'gaf':
        a = pd.read_csv(f'{PROC}/go_annot_{_gov(version)}_ensg.tsv.gz', sep='\t')
        if drop_not: a = a[~a.qualifier.fillna('').str.contains('NOT')]
    else:
        a = pd.read_csv(f'{PROC}/go_ot_{"ot2306" if version == "t0" else "ot2609"}_ensg.tsv.gz', sep='\t')
    if drop_evidence: a = a[~a.evidence.isin(drop_evidence)]
    return a


def _gov(v):
    """Map a release key to the GO file suffix on disk."""
    return 't0_2023-06-11' if v == 't0' else 'current'


# ---------- Reactome
def reactome_members(version='t0', levels='lowest'):
    """ENSG -> Reactome pathway. version 't0' = OT 23.06 targets.pathways (lowest level only);
    'current' = Reactome v98 Ensembl2Reactome (levels='lowest') or _All_Levels (levels='all_levels')."""
    if version == 't0': return pd.read_csv(f'{PROC}/reactome_ot_ot2306_ensg.tsv', sep='\t')
    return pd.read_csv(f'{PROC}/reactome_current_{levels}_ensg.tsv', sep='\t')


def reactome_hierarchy(version='t0'):
    """parent -> child pathway edges (human)."""
    f = 'reactome_ot2306_hierarchy.tsv' if version == 't0' else 'reactome_current_hierarchy_hsa.tsv'
    return pd.read_csv(f'{PROC}/{f}', sep='\t')


# ---------- diseases / labels
def disease_idmap():
    """OT 23.06 disease ID -> OT 26.09 disease ID (rules: same/obsolete/xref_new/xref_old/name; semantic_flag=1 needs review)."""
    return pd.read_csv(f'{PROC}/disease_idmap_ot2306_to_ot2609.tsv', sep='\t')


def t0_clinical_pairs():
    """OT 23.06 (disease, target, rank) from indication x mechanismOfAction; diseaseId_2609 = mapped ID."""
    return pd.read_csv(f'{PROC}/t0_ot2306_clinical_pairs.tsv.gz', sep='\t')


def t1_ph2p_pairs():
    """OT 26.09 ph2+ (disease, target) with in_t0_ph2p, disease_known_at_t0, first_ph2p_date, date_class (pre_T0/post_T0/...)."""
    return pd.read_csv(f'{PROC}/t1_ot2609_ph2p_pairs_vs_t0.tsv.gz', sep='\t', parse_dates=['first_ph2p_date'])


def neuro_diseases(release='26.09'):
    """Diseases whose Open Targets therapeutic areas include the neurological area of that release.

    This is the definition of the neurological subset used throughout the article. The therapeutic
    area identifier differs between releases, so it is looked up per release.
    """
    d = ot(release, 'disease' if release == '26.09' else 'diseases', ['id', 'name', 'therapeuticAreas'])
    return d[d.therapeuticAreas.apply(lambda x: x is not None and NEURO_TA[release] in list(x))]


# ---------- : per-window bundles (the study protocol A1). Built by
# val : labels = first ph2+ report in [2021-06-01, 2023-06-01); inputs OT 21.06, GO 2021-06-16, Reactome OT 21.06, STRING v11.5
# test: labels = first ph2+ report in [2023-06-01, 2026-10-01); inputs OT 23.06, GO 2023-06-11, Reactome OT 23.06, STRING v12.0
# Disease key everywhere = OT 26.09 id ('disease_2609'). TEST labels: do NOT inspect beyond counts before the model is frozen.
WINDOWS = ('val', 'test', 'wm1', 'wm2')   
SEED_VARIANTS = ('nodrug_nolit', 'nodrug_lit', 'genetics')


def bundle(window, part):
    """window in {'val','test'}; part in {labels_strict, labels_approved_subset, labels_approval_new, ambiguous_t1_ph2p,
    labels_strict_reachability, input_clinical_pairs, seeds_long, exclusion, diseases, genes, ppi_all, ppi_combined700,
    ppi_combined700_notm, ppi_physical700, go_terms, go_edges, go_annot_gaf, go_annot_ot, reactome_members, reactome_hierarchy}."""
    assert window in WINDOWS
    return pd.read_parquet(f'{PROC}/neuro_{window}/{part}.parquet')


def seeds(window, variant='nodrug_nolit', min_score=0.0):
    """Disease seed genes from input-time associationByDatasourceDirect (drug/clinical sources already removed).
    'nodrug_nolit' (default; also drops europepmc literature), 'nodrug_lit' (keeps europepmc), 'genetics' (genetic_association only).
    Returns DataFrame disease_2609, targetId, score (max over datasources)."""
    s = bundle(window, 'seeds_long')
    if variant == 'nodrug_nolit': s = s[s.lit == 0]
    elif variant == 'genetics': s = s[s.genetics == 1]
    elif variant != 'nodrug_lit': raise ValueError(variant)
    s = s[s.score > min_score]
    return s.groupby(['d26', 'targetId'], as_index=False).score.max().rename(columns={'d26': 'disease_2609'})


def train_labels(window, min_rank=4):
    """Input-time clinical (disease_2609, targetId) from indication x MoA (primary; rank>=4 = ph2+)."""
    p = bundle(window, 'input_clinical_pairs')
    p = p[(p.rank_ind_moa >= min_rank) & p.d26.notna()]
    return p[['d26', 'targetId']].drop_duplicates().rename(columns={'d26': 'disease_2609'})


def candidates(window, disease, variant='nodrug_nolit'):
    """Candidate genes for one disease = STRING genes - seeds(variant) - input-time ph2+ targets of d and its ancestors/descendants."""
    g = set(bundle(window, 'genes').ENSG)
    s = seeds(window, variant); e = bundle(window, 'exclusion')
    return sorted(g - set(s[s.disease_2609 == disease].targetId) - set(e[e.disease_2609 == disease].targetId))
