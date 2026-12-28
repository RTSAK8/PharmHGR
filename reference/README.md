# Published results and plotting data

These files contain summary statistics for the frozen study. Original input CSVs, per-record predictions, individual ranks and checkpoints are excluded. All metric values are fractions except columns marked `pp`, which give percentage points.

## Benchmark results

| File | Contents |
| --- | --- |
| [dataset_distribution.csv](dataset_distribution.csv) | Table 1. Distinct triples, entities and queries. Multi-answer counts refer to queries with more than one target. |
| [samples.csv](samples.csv) | Twelve task and split combinations. `train`, `val` and `test` count positives. The corresponding `ntrain`, `nval` and `ntest` count sampled negatives. Includes cross-partition collisions and split hashes. |
| [runs.csv](runs.csv) | 1,020 final evaluations, with task, setting, fold, seed, method, split hash, selected step, final step, threshold and nine test metrics |
| [validation_trace.csv.gz](validation_trace.csv.gz) | 22,955 training and validation checks for the final evaluations. Loss components describe training. Threshold and prediction metrics describe validation. |
| [fold.csv](fold.csv) | 204 split summaries averaged over seeds |
| [seeds.csv](seeds.csv) | 340 seed summaries after averaging CV folds equally or taking the single transfer split |
| [summary.csv](summary.csv) | 68 rows of means and sample standard deviations across five seeds |
| [supplementary_tables.csv](supplementary_tables.csv) | 612 metric cells from Tables S1–S4 with printed and recomputed values. The highest-mean comparison includes the full model and ten baselines. |
| [paired.csv](paired.csv) | All 216 full-model versus ablation comparisons across four task and setting combinations, six variants and nine metrics. Positive differences favor the full model. |
| [baseline_validation.csv](baseline_validation.csv) | 1,200 CV and 300 transfer development trials, separate from the final evaluations |
| [relation_coefficients.json](relation_coefficients.json) | Frozen coefficients and prior-adjusted intercept for each task and split. Features follow the order in the [protocol](../docs/protocol.md#model-and-losses). |
| [relation_coverage.csv](relation_coverage.csv) | Counts of positive triples with a drug–gene or gene–disease edge. The final column counts triples for which the gene–disease indicator varies across candidate diseases. |

The two targets are `gene` and `disease`. The `cv` rows use folds 1–5. The `transfer` rows use fold 0. The `arm` column identifies the trained configuration. In the figure files, `full` denotes PharmHGR and `RGCN` denotes the standard `R-GCN` baseline.

## Figure inputs

Run `python figures/render.py` from the repository root. The default input directory is `reference/`. With `--source PATH`, the renderer reads `PATH/runs.csv`, `PATH/figures/query_seeds.csv` and `PATH/figures/frequency_seeds.csv`. The workflow always uses the fixed artwork below. Fresh renders go to `outputs/figures/` or the directory given by `--out`. The [six manuscript PDFs](../figures/published/) remain unchanged. The plotting scripts prefer Arial and fall back to Liberation Sans or DejaVu Sans.

- **Figure 1** renders the [workflow geometry and labels](figures/workflow.json). The network illustration and ranking bars are schematic. [Dataset counts](dataset_distribution.csv) describe the study population.
- **Figure 2** uses 660 evaluations of PharmHGR and ten baselines. [The extraction script](../figures/extract_summary.py) builds [model means](figures/figure2_means.csv), [Recall@1, 5 and 10](figures/figure2_recall.csv) and [individual transfer points](figures/figure2_displayed_points.csv). AUROC and AUPRC whiskers show descriptive 95% Student t intervals across five fold-averaged seeds for cross-validation and one sample standard deviation for transfer. Radar axes vary by metric, task and setting. Compare models within each spoke. Both manuscripts use the PDF. The script also exports an optional TikZ version.
- **Figure 3** pairs [180 evaluations](figures/figure3_evaluations.csv) of `full`, `no_hg` and `no_score`. The [32 rows of results](figures/figure3_source_data.csv) cover AUROC, AUPRC, MRR and Recall@5. For each of the [160 paired differences](figures/figure3_seed_differences.csv), we average folds equally within a seed for cross-validation or take fold 0 for transfer, then calculate 100 × (full − variant). Points denote means and whiskers show ±1 sample standard deviation across five seeds. The scales differ by metric.
- **Supplementary Figure 1** uses [420 evaluations](figures/supp1_evaluations.csv) and [140 seed summaries](figures/supp1_seeds.csv) for the full model and six ablations. [All 216 differences](figures/supp1_source_data.csv) use the same sign and units as Figure 3. Red and blue denote gains for disease and gene completion, respectively. Grey denotes a lower score for the full model and white denotes a tie.
- **Supplementary Figure 2** aggregates [query results by seed](figures/query_seeds.csv) into [seen and unseen groups](figures/query.csv). An open square marks a query seen in a positive training triple of that fold. The query is a drug–disease pair for gene completion or a drug–gene pair for disease completion. Filled circles mark unseen queries.
- **Supplementary Figure 3** aggregates [target frequencies by seed](figures/frequency_seeds.csv) into [four groups](figures/frequency.csv). The number of positive training triples containing the target in that fold determines its group (0, 1, 2–4 or at least 5). Both MRR and Recall@5 use a 0–1 scale.

Supplementary Figures 2 and 3 pool the 1,184 held-out PharmGKB positives within each seed. Training records determine group membership. Only held-out ranks enter the metrics. The [training instructions](../README.md#complete-evaluation) describe how to regenerate the stratified data from authorized inputs and new model outputs.
