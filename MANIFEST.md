# File manifest

Every file in this repository, what it does, and where it is used in the article.
Scripts read their input date from the `NEURO_WINDOW` environment variable (`wm2` = 2017, `wm1` = 2019,
`val` = 2021, `test` = 2023). Data paths live only in `code/graph_construction/data_paths.py`.

## Graph construction (`code/graph_construction/`)

Run the numbered scripts in order.

| file | purpose | article section |
|---|---|---|
| `data_paths.py` | single location of every input resource on disk, set the data root here first | 4.1 |
| `01_map_string_proteins.py` | STRING identifiers to Ensembl genes and symbols | 4.1 |
| `02_map_disease_identifiers.py` | disease identifier mapping between releases, flagging meaning-changing renames | 4.1, 2.6 |
| `03_build_go_reactome.py` | GO annotations and hierarchy, Reactome membership and hierarchy | 4.1 |
| `04_build_clinical_labels.py` | clinical target labels by first reported clinical date | 4.2 |
| `05_build_go_reactome_2021.py` | same as `03` for the 2021 archived release layout | 4.1 |
| `06_map_string_per_window.py` | per-window STRING mapping, because the four windows use different releases | 4.1 |
| `07_build_windows.py` | assembles one complete input window: graph, seeds, features, masks, labels | 4.1, 4.2 |
| `context_base.py` | base context shared by every window: interaction graph, ontologies, seed sets, and the candidate and training masks | 4.1, 4.2 |
| `context_window.py` | window context loader used by the model and the evaluation code | 4.1-4.6 |
| `kg_release.py` | exports a built window as tables plus the statistics reported in the article | 2.1, Table 1 |

## Model (`code/model/`)

| file | purpose | article section |
|---|---|---|
| `model_train.py` | the model: frozen clinical prior, disease context encoder, relation-gated R-GCN, residual head, listwise training objective, and every ablation and control flag | 4.3.1-4.3.3, Figure 1 |
| `run_train.sh` | trains one named configuration in one window for the given seeds | 4.4 |
| `job_variant.sh` | runs `run_train.sh` across all four input dates | 4.4 |

## Evaluation (`code/evaluation/`)

| file | purpose | article section |
|---|---|---|
| `metrics.py` | ranking metrics, disease-level paired bootstrap, stratified AUROC | 4.6 |
| `evaluate_temporal_windows.py` | main evaluation of one temporal window, with confidence intervals and subgroups | 2.2-2.4, Tables 3-5 |
| `analysis_residual_permutation.py` | permutes only the residual across diseases while each disease keeps its own clinical prior | 2.4 |
| `evaluate_depth_controls.py` | one, two and three message-passing layers, and three layers without hierarchy relations | 2.4 |
| `analysis_disease_equal_weighting.py` | disease-equal loss reduction compared with the positive-count reduction of the main model | 2.3 |
| `analysis_identical_disease_cohort.py` | the two test horizons re-aggregated on the identical disease cohort | 2.2 |
| `analysis_sensitivity_ms_and_seeds.py` | exclusion of a single disease identifier, and stratification by disease-associated seed coverage | 2.6 |

## Statistics and provenance (`stats/`)

| file | content |
|---|---|
| `SOURCES.tsv` | every input resource per window: component, release, release date, licence, and whether it may be redistributed |
| `relation_schema.json` | the stored relation types and the nine directed message-passing relations derived from them |
| `kg_stats.json`, `release_summary.json` | node and edge counts per window, as reported in Table 1 |
| `seed_source_counts.json` | number of disease-associated seed pairs contributed by each evidence source |

## Not included

The assembled knowledge graphs and the primary data are not redistributed. See the licence note in
`README.md` and the `redistributed_here` column of `stats/SOURCES.tsv`.
