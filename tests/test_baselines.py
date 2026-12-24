"""The standard baselines use the same locked splits and training seeds as PharmHGR."""
from pathlib import Path

import pandas as pd
import pytest
import torch

from pharmhgr import run
from pharmhgr.data import LOCK
from test_model import tiny_data


def test_all_manuscript_runs_are_schedulable():
    path = Path(__file__).resolve().parents[1] / "reference" / "runs.csv"
    rows = pd.read_csv(path)
    jobs = list(run.schedule("all", "all", None, "paper"))
    assert len(jobs) == len(rows) == 1020
    assert set(jobs) == set(zip(rows.task, rows.fold, rows.seed, rows.arm))
    baselines = list(run.schedule("all", "all", None, "baselines"))
    assert len(baselines) == 600
    for r in rows.itertuples():
        cfg = run.recipe(r.task, r.fold, r.arm)
        assert cfg["split"] == r.split
        if r.arm not in LOCK["arms"]:
            assert cfg["variant"] in (0, 1) and cfg["lr"] > 0


@pytest.mark.parametrize("name", LOCK["baselines"])
def test_baseline_single_head_and_bce_only(name):
    data = tiny_data()
    cfg = run.recipe("gene", 1, name)
    model = run.build_model("gene", name, data, cfg)
    assert model.ranker is model.decoder
    assert not hasattr(model.decoder, "table")
    loss, terms = model.objective(data)
    assert set(terms) == {"bce"}
    torch.testing.assert_close(loss, .30 * terms["bce"])
    loss.backward()
    assert model.decoder.bn1.num_batches_tracked.item() == 1
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    scores, prob, ranks = run.evaluate(model, data, data["pairs"][0])
    assert prob.shape == (6,) and ranks.shape == (3,)
    assert 1 <= min(ranks) <= max(ranks) <= 657
    assert scores["threshold"] in prob


def test_validation_only_recipe_selection():
    from pharmhgr.selection import select

    table = Path(__file__).resolve().parents[1] / "reference" / "baseline_validation.csv"
    history = pd.read_csv(table)
    assert len(history) == 1500
    assert select(history) == LOCK["baseline_recipes"]
    with pytest.raises(ValueError):
        select(history.iloc[1:])


def test_baseline_train_and_reload(tmp_path, monkeypatch):
    data = tiny_data()
    data["pairs"] *= 3
    monkeypatch.setattr(run, "MAX_STEPS", 1)
    args = ("disease", 0, 2101, "R-GCN", data)
    result = run.fit(tmp_path, *args)
    assert result["test"]["threshold"] == result["val"]["threshold"]
    assert run.fit(tmp_path, *args, evaluate_only=True)["test"] == result["test"]
