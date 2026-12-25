# Disease-Conditioned Knowledge Graph Learning for Clinical Target Prioritization

Code accompanying the article *Beyond Clinical Momentum: Disease-Conditioned Knowledge Graph Learning for
Clinical Target Prioritization* (**Pharmaceuticals**, Special Issue "AI in Drug Development").

This repository provides the graph-construction code, the model, the evaluation code, and the source,
version and download information needed to rebuild the four historical knowledge graphs used in the study.

## What is and is not included

**Included.** All code, the relation schema, the per-window graph statistics, and a table listing every
input resource with its exact release, release date, licence and download location (`stats/SOURCES.tsv`).

**Not included.** The primary data and the assembled knowledge graphs are *not* redistributed. Several
input resources prohibit third-party redistribution, including STRING v10.0 (used for the 2017 graph, under
the STRING v10 academic licence), the COSMIC Cancer Gene Census, Project Score (CC BY-NC-ND) and Genomics
England PanelApp. Rather than release a partial graph that would not reproduce the published numbers, this
repository provides the procedures that rebuild the graphs from the original sources. `stats/SOURCES.tsv`
records, for each window and component, which resource release was used and whether it may be redistributed.

## Layout

```
code/graph_construction/   identifier mapping, PPI / GO / Reactome assembly, clinical label construction,
                           per-window context building, and the graph export script
code/model/                the model of the article (training, disease conditioning, residual head) and runners
code/evaluation/           ranking metrics, the temporal evaluation, and the control and sensitivity analyses
stats/                     relation schema, per-window node and edge counts, seed-source counts,
                           and the input-resource table (source, release, date, licence, redistribution)
```

`MANIFEST.md` lists every file with its purpose and the section of the article it belongs to.

## Rebuilding the knowledge graphs

1. Download each resource at the release given in `stats/SOURCES.tsv`. Archived releases are available
   from the providers' FTP or archive endpoints listed in that file.
2. Set the data root: either export `NEURO_DATA=/path/to/downloaded/releases`, or place the downloaded releases under `<repository>/data`, which is the default used by `code/graph_construction/data_paths.py`.
3. Run the numbered scripts in `code/graph_construction/` in order, `01` to `07`. They produce the
   per-window context objects used for training and evaluation.
4. `kg_release.py` exports nodes, edges, seeds and per-window statistics from those objects. The exported
   counts should match `stats/release_summary.json` and `stats/kg_stats.json`.

Edge construction in the exported graphs reproduces `relation_mats()` in `code/model/model_train.py`.
Protein-protein interactions are stored once per pair and each other relation in its forward direction
only. The model adds the reverse direction of every relation, giving nine message-passing relation types.

## Model

`code/model/model_train.py` implements the score decomposition s(d,p) = a g(p|d) + h(d,p), where g is the
frozen clinical prior and h is the disease-conditioned residual produced by a relation-gated R-GCN over the
biological knowledge graph. The configuration reported in the article is

```
--hid 32 --layers 2 --epochs 20 --lr 1e-3 --drop 0.1 --batch 16 --nneg 1000 \
--cond gate --tm --tm_aux 0.3 --tm_tag 8y --noamb
```

Five random seeds were used per input date, and reported metrics are averaged over seeds.

The same script provides the ablations and controls reported in the article through additional flags:
`--cond none` (ungated), `--nograph` (no message passing), `--drop_rel` (remove a relation group),
`--rewire` and `--relshuf` (graph randomisation), `--nodis` (disease-independent residual) and
`--nohier` (ontology hierarchy relations removed).

## Running the code

Set `DKG_ROOT` to the repository root and `NEURO_WINDOW` to the input date before running any script:

```bash
export DKG_ROOT=/path/to/this/repository
export NEURO_WINDOW=test          # wm2 = 2017, wm1 = 2019, val = 2021, test = 2023
python code/evaluation/evaluate_temporal_windows.py results/
```

Output locations are taken from `DKG_SCORES`, `DKG_WORK` and `DKG_EXPORT` when those variables are set,
and otherwise default to directories under `DKG_ROOT`. No absolute path is hard-coded in the code, so
`DKG_ROOT` and `NEURO_DATA` are the only two settings needed.

## Requirements

See `requirements.txt`. The reported results were produced with Python 3.13.5, PyTorch 2.7.1 with CUDA
12.8, NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3 and pyarrow 19.0.0, on a single 32 GB GPU. Peak GPU memory
was approximately 12.3 GB for the two-layer model.

## Licence

The code is released under the MIT Licence, see `LICENSE`. Each input resource remains subject to the
licence of its own provider, as recorded in `stats/SOURCES.tsv`.

## Citation

Lee, S.; Lee, C.S. Beyond Clinical Momentum: Disease-Conditioned Knowledge Graph Learning for Clinical
Target Prioritization. *Pharmaceuticals* **2026**. In press.
