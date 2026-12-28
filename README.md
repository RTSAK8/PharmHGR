# PharmHGR

**Pharmacogenomic Hybrid Graph Ranking** predicts missing genes given a drug and a disease, and missing diseases given a drug and a gene. This repository contains the V12 implementation and results for the *Bioinformatics* manuscript. It includes the full model, **10 standard baselines**, **6 matched ablations**, and **three main figures and three supplementary figures**.

[Results](reference/summary.csv) · [All 1,020 evaluations](reference/runs.csv) · [Supplementary Tables S1–S4](reference/supplementary_tables.csv) · [Protocol and data access](docs/protocol.md) · [Baseline implementations](docs/baselines.md)

[![PharmHGR workflow with two graph encoders, gated fusion, classification and ranking heads, and a Relation Score](figures/published/Figure1.png)](figures/published/Figure1.pdf)

## Results

Means over five paired evaluation seeds. Cross-validation averages the five folds equally within each seed. Transfer uses the same 51 DrugBank test positives for all seeds. Recall uses the validation-selected classification threshold. Hit@K measures whether the target ranks in the first K positions.

| Setting | Target | AUROC | AUPRC | F1 | Recall | MRR | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Five-fold CV | Disease | 0.9395 | 0.8906 | 0.8197 | 0.7888 | 0.6112 | 0.5003 | 0.6887 | 0.7405 | 0.7993 |
| Five-fold CV | Gene | 0.8004 | 0.6265 | 0.5670 | 0.6908 | 0.1415 | 0.0677 | 0.1612 | 0.2080 | 0.2814 |
| DrugBank transfer | Disease | 0.9632 | 0.9243 | 0.8812 | 0.8314 | 0.6980 | 0.6039 | 0.7647 | 0.7882 | 0.8549 |
| DrugBank transfer | Gene | 0.9752 | 0.9210 | 0.8440 | 0.9843 | 0.2622 | 0.0941 | 0.3137 | 0.4510 | 0.6196 |

The full model has the highest mean among the 11 methods in 34 of 36 comparisons. Disease classification recall is the exception in both settings. [Per-seed values](reference/seeds.csv) and [paired ablation differences](reference/paired.csv) include all comparisons, including those favoring a variant.

The study is retrospective. A query can occur in multiple partitions, and some sampled training negatives coincide with later positives. The external set was inspected during development. See the [evaluation limitations](docs/protocol.md#interpretation) before interpreting generalization or seed variability.

## Reproduce the figures without the original data

The six figures can be rebuilt on CPU from the bundled results. Start with a fresh clone, or unpack the software archive and run the commands starting at `uv venv` in its root directory.

```bash
git clone https://github.com/RTSAK8/PharmHGR.git
cd PharmHGR
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements-figures.txt
python figures/render.py
```

The [renderer](figures/render.py) writes one folder per figure under `outputs/figures/`. Use `--out PATH` to choose another directory. The [published files](figures/published/) include the exact six PDFs used in both manuscript versions, as well as PNG previews and editable SVGs. For the closest match, use Arial. Other fonts and export metadata can change file bytes. See the [results guide](reference/README.md#figure-inputs) for the input tables, seed aggregation and uncertainty intervals.

| Figure | Analysis | Plotting code | Data |
| --- | --- | --- | --- |
| [1](figures/published/Figure1.pdf) | Workflow from entity features to classification and ranking | [Workflow](figures/plot_overview.py) | [Vector paths and labels](reference/figures/workflow.json) |
| [2](figures/published/Figure2.pdf) | PharmHGR and ten baselines in cross-validation and transfer | [Performance](figures/plot_figure2.py) | [Means](reference/figures/figure2_means.csv) · [Recall@K](reference/figures/figure2_recall.csv) · [Points](reference/figures/figure2_displayed_points.csv) |
| [3](figures/published/Figure3.pdf) | Hypergraph and Relation Score in one matched comparison | [Ablations](figures/plot_figure3.py) | [32 contrasts](reference/figures/figure3_source_data.csv) · [160 seed differences](reference/figures/figure3_seed_differences.csv) |
| [S1](figures/published/SupplementaryFig1.pdf) | All six ablations across nine metrics | [Heatmaps](figures/plot_supp1.py) | [216 contrasts](reference/figures/supp1_source_data.csv) |
| [S2](figures/published/SupplementaryFig2.pdf) | Ranking for seen and unseen queries | [Paired points](figures/plot_queries.py) | [Query strata](reference/figures/query.csv) · [Seeds](reference/figures/query_seeds.csv) |
| [S3](figures/published/SupplementaryFig3.pdf) | Ranking by target frequency in the training fold | [Frequency groups](figures/plot_supp3.py) | [Frequency strata](reference/figures/frequency.csv) · [Seeds](reference/figures/frequency_seeds.csv) |

[![Figure 3. Mean differences and one sample standard deviation for the hypergraph and Relation Score in both tasks and evaluations](figures/published/Figure3.png)](figures/published/Figure3.pdf)

In Figure 3, red circles denote disease completion and blue diamonds denote gene completion. Each value is 100 × (full model − ablated model) averaged over five paired seeds. Whiskers extend one sample standard deviation in each direction. Positive values favor the full model. On DrugBank, the Relation Score improves gene ranking and lowers disease MRR and Recall@5.

## Run the experiments

Use the environment above or create a Python 3.10 virtual environment at the repository root. Install the training dependencies and verify the bundled results.

```bash
uv pip install -r requirements.txt -r requirements-figures.txt pytest
python -m pytest -q
python -m pharmhgr.selection
```

The [synthetic test fixture](tests/test_model.py) builds random features with a fixed seed, four typed edges and six labeled examples. The tests exercise the model, baselines, ablations, evaluation and checkpoint recovery on CPU. The [figure test](tests/test_figures.py) rebuilds all six figures and compares the numerical tables with their archived values. Tests requiring the nine original CSVs are skipped until `PHARMHGR_DATA` is set. The selection command replays 120 baseline configuration choices from 1,500 archived validation fits.

### Data access

The corresponding author can provide the inputs upon reasonable request, subject to the data providers' terms. Keep the nine source CSVs in a private directory. The [input specification](docs/protocol.md#inputs) lists the filenames and columns. [v12.json](pharmhgr/v12.json) records SHA-256 checksums, seeds and fold-specific settings.

```bash
export PHARMHGR_DATA=/path/to/authorized/dataset
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python main.py verify --data "$PHARMHGR_DATA"
python -m pytest -q
```

Verification reconstructs all 12 task and split combinations and checks the ordering of positive and sampled records before training.

### One run

The following commands train PharmHGR, reload the selected checkpoint, then train the R-GCN baseline and the ablation without Relation Score on the same split. Use `--device cpu` for a CPU run. The default output directory is `outputs/`.

```bash
python main.py train --data "$PHARMHGR_DATA" --task gene --fold 1 --seed 3001 --arm full --device cuda
python main.py evaluate --data "$PHARMHGR_DATA" --task gene --fold 1 --seed 3001 --arm full --device cuda
python main.py train --data "$PHARMHGR_DATA" --task gene --fold 1 --seed 3001 --arm R-GCN --device cuda
python main.py train --data "$PHARMHGR_DATA" --task gene --fold 1 --seed 3001 --arm no_score --device cuda
```

### Complete evaluation

```bash
python main.py train --data "$PHARMHGR_DATA" --task all --fold cv --arm paper --device cuda
python main.py train --data "$PHARMHGR_DATA" --task all --fold 0 --arm paper --device cuda
python main.py summarize --out outputs
```

| Option | Meaning |
| --- | --- |
| `--task gene`, `disease`, `all` | One target or both. Omit `--seed` for all five seeds per target. |
| `--fold 1` through `5`, `cv`, `0`, `all` | One CV fold, all CV folds, external transfer, or both settings |
| `--arm full` | PharmHGR with gated fusion, two decoders, Relation Score, QCCL and FALR. This is the default. |
| `--arm all` | PharmHGR and its six ablations, 420 fits over both settings |
| `--arm baselines` | Ten standard single-head baselines, 600 fits |
| `--arm paper` | All 17 configurations, 850 CV fits plus 170 transfer fits |

Individual baseline names are case sensitive. Use `python main.py --help` to list them. The [protocol](docs/protocol.md#ablations) defines each ablation.

Each fit writes `checkpoint.pt`, `metrics.json` and `predictions.npz` under `outputs/<arm>/<task>_f<fold>_s<seed>_<arm>/`. Repeating a command resumes from the latest saved checkpoint or validates and skips completed outputs. Use one writer per run and a separate `--out` directory for an independent repeat. Keep model checkpoints and indexed predictions private.

`summarize` requires complete seeds and folds for every group present. It creates `runs.csv`, `seeds.csv` and `summary.csv`. After completing both settings, run these commands to rebuild the stratified summaries, check dataset counts and plot the new results. The workflow diagram uses the fixed manuscript artwork.

```bash
python -m pharmhgr.analysis --data "$PHARMHGR_DATA" --out outputs
python figures/source_counts.py "$PHARMHGR_DATA" outputs/figures
python figures/render.py --source outputs --out outputs/redrawn
```

## Implementation

- [Data and sampling](pharmhgr/data.py) and [training](pharmhgr/run.py) are shared by all 17 configurations.
- [PharmHGR](pharmhgr/model.py) combines [encoders](pharmhgr/encoders.py), [decoders](pharmhgr/decoder.py), [query conditioning](pharmhgr/query_conditioning.py) and [losses](pharmhgr/losses.py).
- [Baseline adapters](pharmhgr/baselines.py) wrap the [graph operators](pharmhgr/backbones.py) with a single triplet scorer.
- [Evaluation](pharmhgr/evaluate.py), [aggregation](pharmhgr/report.py) and [stratification](pharmhgr/analysis.py) define the reported metrics.

For software versions, seed schedules, model selection and limitations, see the [reproduction protocol](docs/protocol.md).
