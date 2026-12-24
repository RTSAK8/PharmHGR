from pathlib import Path

import pandas as pd

from pharmhgr.data import LOCK
from pharmhgr.evaluate import METRICS
from pharmhgr.report import aggregate


def test_recompute_published_summary_and_seeds_from_runs():
    reference = Path(__file__).resolve().parents[1] / "reference"

    def read(file):
        return pd.read_csv(reference / file)

    runs = read("runs.csv")
    assert len(runs) == 1020
    assert all(LOCK["recipes"][f"{r.task}_f{r.fold}"]["split"] == r.split for r in runs.itertuples())
    seeds, summary = aggregate(runs)
    key = ["setting", "task", "arm"]
    assert len(summary) == 68
    assert len(seeds) == 340
    for frame, expected, ix in ((summary, read("summary.csv"), key),
                                 (seeds, read("seeds.csv"), key + ["seed"])):
        pd.testing.assert_frame_equal(frame.set_index(ix).sort_index(), expected.set_index(ix).sort_index(),
                                      check_like=True, rtol=1e-12, atol=1e-12)
    assert all(m + "_sd" in summary for m in METRICS)


def test_supplementary_tables_match_all_metrics():
    labels = {"PharmHGR": "full", "No Hypergraph": "no_hg", "No R-GCN": "no_rgcn",
              "No Relation Score": "no_score", "No QCCL": "no_qccl", "No FALR": "no_falr",
              "Fixed gate": "fixed_gate"}
    ref = Path(__file__).resolve().parents[1] / "reference"
    table = pd.read_csv(ref / "supplementary_tables.csv")
    summary = pd.read_csv(ref / "summary.csv").set_index(["setting", "task", "arm"])
    assert len(table) == 612 and not table.duplicated(["setting", "task", "method", "metric"]).any()
    for cell in table.itertuples():
        scores = summary.loc[cell.setting, cell.task, labels.get(cell.method, cell.method)]
        metric = cell.metric.lower().replace("@", "")
        for stat in ("mean", "sd"):
            actual = scores[f"{metric}_{stat}"]
            assert abs(actual - getattr(cell, "recomputed_" + stat)) < 1e-12
            assert abs(actual - getattr(cell, "printed_" + stat)) <= .00005


def test_checkpoint_selection_in_archived_traces():
    ref = Path(__file__).resolve().parents[1] / "reference"
    trace = pd.read_csv(ref / "validation_trace.csv.gz", float_precision="round_trip")
    runs = pd.read_csv(ref / "runs.csv", float_precision="round_trip")
    keys = ["task", "fold", "arm", "seed"]
    chosen = trace.loc[trace.groupby(keys).mrr.idxmax()]
    assert len(chosen) == len(runs)
    for column in ("step", "threshold"):
        pd.testing.assert_series_equal(chosen.set_index(keys)[column].sort_index(),
                                       runs.set_index(keys)[column].sort_index(), check_exact=True)
