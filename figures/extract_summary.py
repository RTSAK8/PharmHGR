"""Build the original Figure 2 plotting inputs from the fixed v12 test scores."""
import sys
import csv
from pathlib import Path
import numpy as np

ROOT = Path.cwd()
METHODS = ['MLP','GCN','GraphSAGE','GAT','APPNP','R-GCN','HAN','GRAMA-GCN','GrokFormer','TF-HNN','full']
LABELS = {'full': 'PharmHGR', 'R-GCN': 'RGCN'}
TASKS = {'disease': [2101, 2203, 2309, 2411, 2521], 'gene': [3001, 3109, 3203, 3307, 3413]}
METRICS = dict(auroc='AUROC', auprc='AUPRC', f1='F1', mrr='MRR', hit3='Hit@3', hit5='Hit@5', hit10='Recall@10')
T_975_DF4 = 2.7764451051977987


def write(name, header, rows):
    with (ROOT/name).open('w', newline='') as f:
        output = csv.writer(f, lineterminator='\n')
        output.writerow(header)
        output.writerows(rows)


with Path(sys.argv[1]).open() as f:
    data = {(r['task'], r['arm'], int(r['fold']), int(r['seed'])): r
            for r in csv.DictReader(f) if r['arm'] in METHODS}
assert len(data) == 660
means, recall, points = [], [], []
for cv, setting in [(True, 'Cross-validation'), (False, 'Cross-dataset')]:
    folds = [1, 2, 3, 4, 5] if cv else [0]
    for task, seeds in TASKS.items():
        for arm in METHODS:
            method = LABELS.get(arm, arm)
            for metric in list(METRICS) + ['hit1']:
                v = np.array([np.mean([float(data[task, arm, fold, seed][metric]) for fold in folds]) for seed in seeds])
                mean, sd = v.mean(), v.std(ddof=1)
                assert len(v) == 5 and 0 <= v.min() <= v.max() <= 1
                if metric in ('hit1', 'hit5', 'hit10'):
                    recall.append([setting, task.title(), method, int(metric[3:]), mean, len(v), Path(sys.argv[1]).name])
                if metric in METRICS:
                    spread, spread_type = '', ''
                    if metric in ('auroc', 'auprc'):
                        spread_type = 'seed_t_halfwidth' if cv else 'sample_sd'
                        spread = T_975_DF4 * sd / np.sqrt(len(v)) if cv else sd
                        assert 0 <= mean-spread and mean+spread <= 1.05
                        if not cv:
                            points.extend([task.title(), method, METRICS[metric], i+1, seed, v[i]]
                                          for i, seed in enumerate(seeds))
                    means.append([setting, task.title(), method, len(v), METRICS[metric], mean,
                                  spread_type, spread, Path(sys.argv[1]).name])
assert len(means) == 308 and len(recall) == 132 and len(points) == 220
write('figure2_means.csv', ['setting','task','method','n_runs','metric','mean','spread_type','spread','source'], means)
write('figure2_recall.csv', ['setting','task','method','K','mean_recall','n_runs','source'], recall)
write('figure2_displayed_points.csv', ['task','method','metric','display_index_within_bar','seed','score'], points)
