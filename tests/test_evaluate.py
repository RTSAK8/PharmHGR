from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pharmhgr.evaluate import classification, raw_ranks


def test_validation_threshold_is_reused_and_area_is_trapezoidal():
    y = np.array([1, 0, 1, 0])
    prob = np.array([.95, .75, .55, .4])
    val = classification(y, prob)
    assert val["threshold"] == .55
    assert val["auprc"] == pytest.approx((1 + (.5 + 2/3) / 2) / 2)
    test = classification(y, prob / 2, val["threshold"])
    assert test["f1"] == test["recall"] == 0
    assert test["threshold"] == .55


@pytest.mark.parametrize("task,high", [("gene", 888), ("disease", 1039)])
def test_full_vocabulary_without_filtering(task, high):
    # The two positives share a query. The higher answer is still ranked
    # ahead of the second true answer when evaluating the latter.
    pos = torch.tensor([[0, 888, 1039], [0, 888, 1039]])
    pos[1, 1 if task == "gene" else 2] = high - 1
    def score(z, drug, gene, disease):
        return (gene if task == "gene" else disease).float()
    model = SimpleNamespace(task=task, ranker=score)
    assert raw_ranks(model, None, pos).tolist() == [1, 2]
