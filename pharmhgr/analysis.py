"""Rebuild aggregate Relation Score coverage and out-of-fold figure inputs."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DIMS, Inputs, LOCK, TARGET, split


def coverage(inputs):
    """Each positive contributes once, independent of model, task and seed."""
    edges, types = (x.numpy() for x in inputs.binary)
    dg, gs = [set(map(tuple, edges[:, types == k].T)) for k in (1, 3)]
    start = sum(DIMS[:2])
    diseases = Counter(g for g, s in gs if s >= start)
    rows = []
    for setting, triples in (("cv", inputs.source), ("transfer", inputs.target)):
        rows.append(dict(setting=setting, n=len(triples),
                         drug_gene=sum((d, g) in dg for d, g, s in triples[:, :3]),
                         gene_disease=sum((g, s) in gs for d, g, s in triples[:, :3]),
                         disease_indicator_varies=sum(0 < diseases[g] < DIMS[2] for g in triples[:, 1])))
    return pd.DataFrame(rows)


def strata(inputs, root):
    """Pool held-out positives across folds before grouping by seed and stratum."""
    fits = pd.read_csv(root / "runs.csv", float_precision="round_trip")
    rows = []
    for task, target in TARGET.items():
        pooled = set()
        query = [0, 3 - target]
        for fold in range(1, 6):
            (_, train), _, (_, test) = split(inputs, task, fold)
            assert set(map(tuple, test)).isdisjoint(set(map(tuple, train)) | pooled)
            pooled.update(map(tuple, test))
            pairs = set(map(tuple, train[:, query]))
            counts = Counter(train[:, target])
            seen = np.array([tuple(q) in pairs for q in test[:, query]])
            freq = np.array([counts[x] for x in test[:, target]])
            group = fits[(fits.task == task) & (fits.fold == fold)]
            for method in ["full", *LOCK["baselines"]]:
                runs = group[group.arm == method]
                if sorted(runs.seed) != sorted(LOCK["seeds"][task]):
                    raise ValueError(f"Expected all five seeds for {task}, fold {fold}, {method}")
                for run in runs.itertuples():
                    tag = f"{task}_f{fold}_s{run.seed}_{method}"
                    with np.load(root / method / tag / "predictions.npz") as data:
                        np.testing.assert_array_equal(data["test_pos"], test)
                        rank = data["test_rank"]
                    np.testing.assert_allclose([(1 / rank).mean(), (rank <= 5).mean()],
                                               [run.mrr, run.hit5], atol=1e-12, rtol=0)
                    rows.append(pd.DataFrame(dict(
                        task=task, method=method, seed=run.seed,
                        query=np.where(seen, "Seen", "Unseen"),
                        frequency=np.select([freq == 0, freq == 1, freq <= 4], ["0", "1", "2-4"], default="5+"),
                        mrr=1 / rank, hit1=rank <= 1, hit3=rank <= 3, hit5=rank <= 5, hit10=rank <= 10)))
        assert len(pooled) == len(inputs.source)
    data = pd.concat(rows)
    for key in ("query", "frequency"):
        idx = ["task", "method", key, "seed"]
        grouped = data.groupby(idx)
        seeds = grouped[["mrr", "hit1", "hit3", "hit5", "hit10"]].mean().assign(n=grouped.size())
        assert seeds.n.groupby(level=["task", "method", "seed"]).sum().eq(len(inputs.source)).all()
        if key == "frequency":
            seeds = seeds[["n", "mrr", "hit5"]].rename(columns={"hit5": "recall5"})
        yield key, seeds.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    inputs = Inputs(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    coverage(inputs).to_csv(args.out / "relation_coverage.csv", index=False)
    if not args.coverage_only:
        folder = args.out / "figures"
        folder.mkdir(exist_ok=True)
        for key, table in strata(inputs, args.out):
            table.to_csv(folder / f"{key}_seeds.csv", index=False)
