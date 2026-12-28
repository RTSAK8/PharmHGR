"""Reproduce Supplementary Figure 1 from v12 test evaluations."""
import sys
import csv
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT = Path.cwd()
ARMS = ["no_hg", "no_rgcn", "no_score", "no_qccl", "no_falr", "fixed_gate"]
HEADERS = ["Hypergraph", "R-GCN", "Relation\nScore", "QCCL", "FALR", "Gated\nfusion"]
METRICS = ["auroc", "auprc", "f1", "recall", "mrr", "hit1", "hit3", "hit5", "hit10"]
LABELS = ["AUROC", "AUPRC", "F1", "Recall", "MRR", "Hit@1", "Hit@3", "Hit@5", "Hit@10"]
SETTINGS = ["cv", "transfer"]
SEEDS = {"disease": [2101, 2203, 2309, 2411, 2521], "gene": [3001, 3109, 3203, 3307, 3413]}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, fields, rows):
    with (ROOT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scores(path):
    rows = [r for r in read(path) if r["arm"] in ["full"] + ARMS]
    data = {(r["task"], r["arm"], int(r["fold"]), int(r["seed"])):
            np.array([float(r[k]) for k in METRICS]) for r in rows}
    assert len(data) == len(rows) == 420
    save("evaluations.csv", ["task", "arm", "fold", "seed"] + METRICS, rows)
    means, cells = [], {}
    for setting in SETTINGS:
        folds = range(1, 6) if setting == "cv" else [0]
        for task, seeds in SEEDS.items():
            matched = {}
            for arm in ["full"] + ARMS:
                values = np.array([np.mean([data[task, arm, f, seed] for f in folds], axis=0) for seed in seeds])
                assert np.all((values >= 0) & (values <= 1))
                matched[arm] = values
                for seed, scores in zip(seeds, values):
                    means.append(dict(setting=setting, task=task, arm=arm, seed=seed, **dict(zip(METRICS, scores))))
            for i, metric in enumerate(METRICS):
                full = matched["full"][:, i]
                for arm in ARMS:
                    variant = matched[arm][:, i]
                    key = setting, task, arm, metric
                    delta = (full - variant).mean()
                    sd = (full - variant).std(ddof=1)
                    pp = 0. if abs(delta) <= 1e-12 else 100 * delta
                    assert pp == 0 or .005 <= abs(pp) <= 25
                    label = f"{pp:+.2f}".replace("-", "−") if pp else "0.00"
                    cells[key] = dict(setting=setting, task=task, variant=arm, metric=metric,
                                      full_mean=full.mean(), variant_mean=variant.mean(),
                                      delta_pp=pp, paired_sd_pp=100 * sd, label=label)
    assert len(means) == 140 and len(cells) == 216
    save("seeds.csv", ["setting", "task", "arm", "seed"] + METRICS, means)
    save("source_data.csv", list(next(iter(cells.values()))), cells.values())
    return cells


INK, MUTED, GRID = "#182C3F", "#506477", "#DEE6EE"
GAIN = [["#FCF0EF", "#F8DCD9", "#F4BCB9", "#EE9B98", "#E27977", "#B23A3E"],
        ["#EEF5FC", "#D9E9F9", "#B7D4EE", "#8BB7DE", "#6D9ECE", "#205EA2"]]
LOSS = ["#F1F3F5", "#DFE3E8", "#C8D1DA", "#A7B4C1", "#8598AA", "#455B72"]
EDGES = [0, .5, 1, 2, 5, 10, 25]
W, H = np.array([165, 140]) * 72 / 25.4
LEFT, GAP, ROW = 33, 8, 13.4
COL = (W - LEFT - GAP - 2) / 12
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in fonts)
mpl.rcParams.update({"font.family": font, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                     "svg.hashsalt": "PharmHGR-supp1", "figure.facecolor": "white", "savefig.facecolor": "white"})


def color(pp, task_idx):
    if pp == 0:
        return "white"
    return (GAIN[task_idx] if pp > 0 else LOSS)[np.searchsorted(EDGES[1:-1], abs(pp), side="right")]


def draw(cells):
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)

    def text(x, y, label, size=7, bold=False, c=INK, ha="center"):
        return fig.text(x/W, 1-y/H, label, va="center", ha=ha, fontsize=size, color=c,
                        linespacing=1, fontweight="bold" if bold else "normal")

    def rect(x, y, w, h, fill):
        fig.add_artist(Rectangle((x/W, 1-(y+h)/H), w/W, h/H, transform=fig.transFigure,
                                 facecolor=fill, edgecolor="none", zorder=0))

    for panel, setting in enumerate(SETTINGS):
        base = panel * 174
        text(2, base+7, "AB"[panel], 10.4, True, "#111E26", "left")
        title = "Five-fold cross-validation" if not panel else "Cross-dataset evaluation"
        text(16, base+7, title, 8.7, True, ha="left")
        text(W-3, base+7, "PharmGKB" if not panel else "PharmGKB → DrugBank", 7.4, c=MUTED, ha="right")
        rect(2, base+14, W-4, .55, GRID)
        for task_idx, task in enumerate(SEEDS):
            left = LEFT + task_idx * (6 * COL + GAP)
            text(left+3*COL, base+21, task.title(), 8, True, GAIN[task_idx][-1])
            for j, (arm, header) in enumerate(zip(ARMS, HEADERS)):
                x = left + j*COL
                text(x+COL/2, base+33, header, 6.15, True, MUTED)
                for i, metric in enumerate(METRICS):
                    y = base + 42 + i*ROW + (2 if i >= 4 else 0)
                    if not j and not task_idx:
                        text(LEFT-4, y+ROW/2, LABELS[i], 7.1, True, ha="right")
                    cell = cells[setting, task, arm, metric]
                    fill = color(cell["delta_pp"], task_idx)
                    rect(x+.38, y+.38, COL-.76, ROW-.76, fill)
                    fg = "white" if fill in (GAIN[task_idx][-1], LOSS[-1]) else INK
                    text(x+COL/2, y+ROW/2, cell["label"], 7.35, c=fg)

    text(W/2, 346, "Full model − variant (points)", 7.6, True)
    text(W/2-69, 355, "Variant higher", 6.85, True, MUTED)
    text(W/2+69, 355, "Full model higher", 6.85, True, MUTED)
    step = 23
    start = W/2 - 6*step
    for i, fill in enumerate(LOSS[::-1]):
        rect(start+i*step+.25, 360, step-.5, 16, fill)
    for k, ramp in enumerate(GAIN):
        for i, fill in enumerate(ramp):
            rect(start+(6+i)*step+.25, 360+8.5*k, step-.5, 7.5, fill)
        text(W-start+6, 363.75+8.5*k, ["Disease","Gene"][k], 7.1, True, ramp[-1], "left")

    for i, tick in enumerate([-k for k in reversed(EDGES[1:])] + EDGES):
        text(start+i*step, 383.3, f"{tick:g}".replace("-", "−"), 6.6, c=MUTED)
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in fig.texts]
    for n, box in enumerate(boxes):
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
        assert not any(box.overlaps(b) for b in boxes[:n]), fig.texts[n]
    for ext in ("pdf", "svg", "png"):
        fig.savefig(ROOT/f"SupplementaryFig1.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    draw(scores(Path(sys.argv[1])))
