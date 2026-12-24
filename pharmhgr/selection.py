"""Replay the ten baseline recipe choices using only development-set results."""
from math import fsum, sqrt
from pathlib import Path

import pandas as pd

from .data import LOCK


DEV_SEEDS = {"gene": [2657, 2711, 2833], "disease": [1637, 1741, 1871]}


def select(history):
    """Choose the best mean validation score for each task, split and baseline."""
    if len(history) != 1500:
        raise ValueError("Expected 1,200 CV and 300 transfer development fits")
    groups = history.groupby(["task", "fold", "method", "lr", "variant"])
    choices = {}
    for task, seeds in DEV_SEEDS.items():
        for fold in (1, 2, 3, 4, 5, 0):
            settings = {}
            for name in LOCK["baselines"]:
                rates = (.0005, .002) if name == "GrokFormer" else (.002, .005)
                grid = [(lr, variant) for lr in rates for variant in (0, 1)]
                if fold == 0:
                    votes = sum(choices[f"{task}_f{i}"][name]["variant"] for i in range(1, 6))
                    grid.append((round(sqrt(rates[0] * rates[1]), 8), int(votes >= 3)))
                ranked = []
                for lr, variant in grid:
                    key = task, fold, name, lr, variant
                    if key not in groups.groups:
                        raise ValueError(f"Missing validation trials for {key}")
                    trials = groups.get_group(key)
                    if sorted(trials.seed) != seeds:
                        raise ValueError(f"Unexpected validation seeds for {key}")
                    auc, pr, mrr = [fsum(trials[k]) / 3 for k in ("auroc", "auprc", "mrr")]
                    if not all(0 <= v <= 1 for v in (auc, pr, mrr)):
                        raise ValueError(f"Invalid validation metric for {key}")
                    score = .4 * auc + .4 * pr + .2 * mrr
                    ranked.append((-score, -pr, -auc, -mrr, lr, variant))
                lr, variant = min(ranked)[-2:]
                settings[name] = {"lr": lr, "variant": variant}
            choices[f"{task}_f{fold}"] = settings
    return choices


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "reference" / "baseline_validation.csv"
    chosen = select(pd.read_csv(path, float_precision="round_trip"))
    if chosen != LOCK["baseline_recipes"]:
        raise ValueError("Replayed selection differs from v12.json")
    print("Verified all 120 baseline settings from 1,500 development fits.")
