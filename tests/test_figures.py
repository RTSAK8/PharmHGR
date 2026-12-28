"""Exercise the same public rendering command used by readers."""
from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_manuscript_figures_from_shareable_results(tmp_path):
    subprocess.run([sys.executable, "figures/render.py", "--out", str(tmp_path)],
                   cwd=ROOT, check=True)
    names = {"Figure1", "Figure2", "Figure3", "SupplementaryFig1",
             "SupplementaryFig2", "SupplementaryFig3"}
    assert {p.stem for p in tmp_path.glob("*/*.pdf")} == names
    published = ROOT / "figures" / "published"
    assert {p.stem for p in published.glob("*.pdf")} == names
    for name in names:
        for ext in ("pdf", "png", "svg"):
            filename = f"{name}.{ext}"
            assert (tmp_path / name / filename).stat().st_size > 0
            assert (published / filename).stat().st_size > 0

    # Independent of font and PDF metadata, check the plotted tables.
    tables = {
        "Figure2/figure2_means.csv": "figure2_means.csv",
        "Figure2/figure2_recall.csv": "figure2_recall.csv",
        "Figure2/figure2_displayed_points.csv": "figure2_displayed_points.csv",
        "Figure3/evaluations.csv": "figure3_evaluations.csv",
        "Figure3/source_data.csv": "figure3_source_data.csv",
        "Figure3/seed_differences.csv": "figure3_seed_differences.csv",
        "SupplementaryFig1/evaluations.csv": "supp1_evaluations.csv",
        "SupplementaryFig1/seeds.csv": "supp1_seeds.csv",
        "SupplementaryFig1/source_data.csv": "supp1_source_data.csv",
        "SupplementaryFig2/query.csv": "query.csv",
        "SupplementaryFig3/frequency.csv": "frequency.csv",
    }
    for output, reference in tables.items():
        actual = pd.read_csv(tmp_path / output)
        expected = pd.read_csv(ROOT / "reference" / "figures" / reference)
        if output.endswith("/evaluations.csv"):
            keys = ["task", "arm", "fold", "seed"]
            actual = actual.set_index(keys, verify_integrity=True).sort_index()
            expected = expected.set_index(keys, verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-12)
