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

Run `python figures/render.py` from the repository root. Rendering reads [runs.csv](runs.csv) and three compact files in [figures/](figures/). The remaining tables in that directory are provided for direct inspection. Font availability can change spacing. The renderers look for Arial, Liberation Sans or DejaVu Sans. The published PDFs preserve the submitted layout.

- **Figure 1** uses [overview_data.json](figures/overview_data.json) with the three example triplets shown in the diagram, scaled feature tiles and aggregate graph counts.
- **Figure 2** uses the 660 evaluations of PharmHGR and the ten baselines. For AUROC and AUPRC, the CV bars use 95% Student t intervals across five fold-averaged seeds. Transfer error bars show sample standard deviations. The recall curves use rank cutoffs of 1, 5 and 10.
- **Figure 3** uses 180 matched evaluations of `full`, `no_hg` and `no_score`. Differences are computed within seeds before averaging. [Individual differences](figures/figure3_seed_differences.csv) accompany the plotted summaries.
- **Figure 4** uses [target-frequency summaries](figures/frequency_seeds.csv). Each held-out positive is grouped by the number of its target's positive training triples in that fold.
- **Supplementary Figure 1** uses all 420 full-model and ablation evaluations. Each cell gives 100 times the mean paired difference between the full model and the variant.
- **Supplementary Figure 2** uses [query summaries](figures/query_seeds.csv). A seen query has a matching drug–disease pair for Gene or a matching drug–gene pair for Disease in the positive training triples of the corresponding fold.

The two stratified figures pool the 1,184 held-out positives within each seed. Training membership determines the strata. Training scores are excluded. The aggregate files let readers plot these results without accessing the underlying records. The [training instructions](../README.md#complete-evaluation) describe how to regenerate them from authorized inputs and new model outputs.
