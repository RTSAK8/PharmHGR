import json

import numpy as np
import pytest

from pharmhgr import run
from pharmhgr.data import LOCK
from test_model import tiny_data


def test_interruption_resume_and_best_checkpoint(tmp_path, monkeypatch):
    data = tiny_data()
    data["pairs"] *= 3
    monkeypatch.setattr(run, "MAX_STEPS", 10)
    args = ("gene", 1, 3001, "full", data)
    direct = run.fit(tmp_path / "one", *args)
    original = run.evaluate

    def interrupt(*args, **kwargs):
        raise RuntimeError("simulated interruption")

    with monkeypatch.context() as patch:
        saved = run.save_checkpoint

        def stop_after_save(*args, **kwargs):
            saved(*args, **kwargs)
            patch.setattr(run, "evaluate", interrupt)
        patch.setattr(run, "save_checkpoint", stop_after_save)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            run.fit(tmp_path / "two", *args)

    assert run.evaluate is original
    resumed = run.fit(tmp_path / "two", *args)
    assert resumed == direct
    assert resumed["test"]["threshold"] == resumed["val"]["threshold"]
    assert run.fit(tmp_path / "two", *args, evaluate_only=True)["test"] == direct["test"]
    assert json.loads((tmp_path / "two" / "metrics.json").read_text()) == resumed
    with np.load(tmp_path / "two" / "predictions.npz") as pred:
        assert pred["test_prob"].shape == (6,)
        assert pred["test_rank"].shape == (3,)
    with pytest.raises(ValueError):
        run.fit(tmp_path / "two", "gene", 1, 3109, "full", data)


def test_seeds_are_task_specific():
    assert len(LOCK["arms"]) == 7
    assert len(list(run.schedule("all", "all", None, "all"))) == 420
    with pytest.raises(ValueError):
        list(run.schedule("disease", "1", 3001, "full"))
