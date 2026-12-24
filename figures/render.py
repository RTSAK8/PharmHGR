"""Rebuild all six manuscript figures from shareable summaries, without PyTorch."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def query_summary(path, out):
    frame = pd.read_csv(path, float_precision="round_trip")
    keys = ["task", "method", "query"]
    metrics = ["mrr", "hit1", "hit3", "hit5", "hit10"]
    groups = frame.groupby(keys)
    assert len(frame) == 220 and not frame.duplicated(keys + ["seed"]).any()
    assert groups.seed.nunique().eq(5).all() and groups.n.nunique().eq(1).all()
    assert frame.groupby(["task", "method", "seed"]).n.sum().eq(1184).all()
    table = groups[metrics].mean().join(groups.n.first())
    table.join(groups[metrics].std().add_suffix("_sd")).to_csv(out / "query.csv")


def render(source, out):
    runs = source / "runs.csv"
    data = source / "figures"

    def draw(label, script, *args):
        folder = out / label
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, HERE / script, *args], cwd=folder, check=True)

    for label, name in (("Figure1", "overview_data.json"), ("Figure4", "frequency_seeds.csv")):
        (out / label).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(data / name, out / label / name)
    draw("Figure1", "plot_overview.py")
    draw("Figure2", "extract_summary.py", runs)
    draw("Figure2", "plot_figure2.py")
    draw("Figure3", "plot_figure3.py", "--runs", runs)
    draw("Figure4", "plot_figure4.py")
    draw("SupplementaryFig1", "plot_supp1.py", runs)
    folder = out / "SupplementaryFig2"
    folder.mkdir(parents=True, exist_ok=True)
    query_summary(data / "query_seeds.csv", folder)
    draw(folder.name, "plot_queries.py")
    print(f"Rendered Figures 1–4 and Supplementary Figures 1–2 in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "reference")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures")
    args = parser.parse_args()
    render(args.source.resolve(), args.out.resolve())
