"""Summarize complete sets of five paired seeds, weighting each CV fold equally."""
from itertools import product
import json

import pandas as pd

from .data import LOCK, recipe
from .evaluate import METRICS


def aggregate(runs):
    key = ["setting", "task", "arm"]
    for (setting, task, arm), group in runs.groupby(key):
        folds = {"cv": range(1, 6), "transfer": [0]}[setting]
        expected = sorted(product(folds, LOCK["seeds"][task]))
        if sorted(zip(group.fold, group.seed)) != expected:
            raise ValueError(f"Incomplete or duplicate runs for {setting}, {task}, {arm}")
    seeds = runs.groupby(key + ["seed"])[list(METRICS)].mean().reset_index()
    summary = seeds.groupby(key)[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{m}_{'sd' if stat == 'std' else stat}" for m, stat in summary.columns]
    return seeds, summary.reset_index()


def summarize(root):
    rows = []
    for path in sorted(root.glob("*/*/metrics.json")):
        result = json.loads(path.read_text())
        run = result["run"]
        task, fold = run["task"], run["fold"]
        if (run["protocol"] != LOCK["protocol_sha256"] or
                run["params"] != recipe(task, fold, run["arm"])):
            raise ValueError(f"Unrecognized run in {path}")
        rows.append(dict(setting="cv" if fold else "transfer", task=task, arm=run["arm"],
                         seed=run["seed"], fold=fold, split=run["params"]["split"],
                         step=result["step"], steps=result["steps"], **result["test"]))
    if not rows:
        raise FileNotFoundError(f"No completed runs in {root}")
    runs = pd.DataFrame(rows)
    seeds, summary = aggregate(runs)
    runs.to_csv(root / "runs.csv", index=False)
    seeds.to_csv(root / "seeds.csv", index=False)
    summary.to_csv(root / "summary.csv", index=False)
    print(f"Wrote {len(summary)} groups from {len(runs)} runs to {root}")
