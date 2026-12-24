"""Run with PHARMHGR_DATA pointing to the nine licensed input files."""
import os

import pytest
import torch

from pharmhgr.data import Inputs, split


@pytest.fixture(scope="module")
def inputs():
    if "PHARMHGR_DATA" not in os.environ:
        pytest.skip("set PHARMHGR_DATA to check the original data hashes")
    return Inputs(os.environ["PHARMHGR_DATA"])


@pytest.mark.parametrize("task", ("gene", "disease"))
def test_original_partitions_and_order(inputs, task):
    assert [tuple(x.shape) for x in inputs.features] == [(232, 768), (657, 1024), (151, 768)]
    assert torch.bincount(inputs.binary[1]).tolist() == [4568, 3564, 61812, 2844]
    # split() checks the archived hash over positives and shuffled labelled rows.
    seen, overlaps = [], []
    for fold in range(6):
        pairs = split(inputs, task, fold)
        assert all(x.flags.f_contiguous for pair in pairs for x in pair)
        train, _, test = pairs
        seen.append(len(test[1]))
        negatives = set(map(tuple, train[0][train[0][:, 3] == 0, :3]))
        overlaps.append(len(negatives & set(map(tuple, test[1]))))
    assert seen == [51, 237, 237, 237, 237, 236]
    assert (overlaps[0], sum(overlaps[1:])) == {"gene": (2, 14), "disease": (0, 4)}[task]


def test_held_out_relation_coverage(inputs):
    from pharmhgr.analysis import coverage
    table = coverage(inputs)
    assert list(table.n) == [1184, 51]
    assert list(table.drug_gene) == [311, 41]
    assert list(table.gene_disease) == [170, 1]
    assert list(table.disease_indicator_varies) == [853, 47]
