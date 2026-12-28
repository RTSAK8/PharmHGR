"""Pool held-out positive ranks by target frequency and render the two tasks."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path.cwd()
METHODS = ["full", "MLP", "GCN", "GraphSAGE", "GAT", "APPNP", "R-GCN",
           "HAN", "GRAMA-GCN", "GrokFormer", "TF-HNN"]
SEEDS = {"disease": [2101, 2203, 2309, 2411, 2521],
         "gene": [3001, 3109, 3203, 3307, 3413]}
BINS = ["0", "1", "2-4", "5+"]
LABELS = ["0", "1", "2–4", "≥5"]
METRICS = ["mrr", "recall5"]


def write(name, rows):
    with (ROOT / name).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def summarize():
    records = read(ROOT / "frequency_seeds.csv")
    data = {(r["task"], r["method"], int(r["seed"]), r["frequency"]): r for r in records}
    assert len(data) == len(records) == 440
    summary, panels = [], []
    for task, seeds in SEEDS.items():
        means = np.empty((len(METHODS), len(BINS), len(METRICS)))
        counts = {}
        for m, method in enumerate(METHODS):
            for b, label in enumerate(BINS):
                rs = [data[task, method, seed, label] for seed in seeds]
                for r in rs:
                    assert counts.setdefault(label, int(r["n"])) == int(r["n"]) > 0
                values = np.array([[float(r[k]) for k in METRICS] for r in rs])
                assert np.all((values >= 0) & (values <= 1))
                means[m, b] = values.mean(axis=0)
                summary.append(dict(task=task, method=method, frequency=label, n=counts[label],
                                    **dict(zip(METRICS, means[m, b])),
                                    **dict(zip([k+"_sd" for k in METRICS], values.std(axis=0, ddof=1)))))
        assert sum(counts.values()) == 1184
        panels.append((task, counts, means))
        print(task, counts, "PharmHGR", means[0].round(5), "column leaders",
              np.array(METHODS)[means.argmax(axis=0)])
    write("frequency.csv", summary)
    return panels


def draw(panels):
    width, height = 170, 81.5
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in fonts)
    mpl.rcParams.update({"font.family": font, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "PharmHGR-4", "figure.facecolor": "white"})
    fig = plt.figure(figsize=(width/25.4, height/25.4))
    w, h = fig.get_size_inches()*72
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    ink, muted = "#182C3F", "#506477"
    accents = ["#B23A3E", "#205EA2"]
    scales = [LinearSegmentedColormap.from_list(name, colors, N=1024) for name, colors in [
        ("Disease", ["#FFF8F7","#FAD4D2","#F3A5A2","#DE7370","#B23A3E","#701F2A"]),
        ("Gene", ["#F6FAFF","#D0E4F6","#9EC5E7","#609BD0","#205EA2","#103961"])]]

    def text(x, y, label, size=7, bold=False, color=ink, align="center"):
        ax.text(x, y, label, ha=align, va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=color)

    def box(x, y, dx, dy, color):
        ax.add_patch(Rectangle((x, y), dx, dy, ec="none", fc=color))

    def foreground(rgb):
        c = np.asarray(rgb[:3])
        linear = np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
        return "#061E28" if linear @ [.2126, .7152, .0722] > .21 else "white"

    # DejaVu Sans has a wider bold face than Arial and Liberation Sans.
    wide = font == "DejaVu Sans"
    left = 64 if wide else 56
    outer_gap, inner_gap = 11, 4.6
    span = (w - 2 - left - outer_gap)/2
    dx, dy, start = (span - inner_gap)/8, 13.0, 50
    text(left-4, 32.5, "Training count", 7.1, True, align="right")
    text(left-4, 43, "Test triplets", 7.0, color=muted, align="right")
    for row, method in enumerate(METHODS):
        y = start + row*dy + (2.0 if row else 0)
        text(left-4, y+dy/2, "PharmHGR" if method=="full" else method, 7.1,
             row==0, ink, "right")
    for i, (task, counts, means) in enumerate(panels):
        x0 = left + i*(span + outer_gap)
        text(x0, 9.4, "AB"[i], 10.0, True, align="left")
        text(x0+14, 9.4, task.title()+" completion", 8.3, True, accents[i], "left")
        for j, title in enumerate(["MRR", "Recall@5"]):
            x = x0 + j*(4*dx + inner_gap)
            text(x+2*dx, 21.3, title, 7.5, True)
            box(x, 26.6, 4*dx, .52, "#849BA6")
            for col, label in enumerate(BINS):
                xx = x + col*dx
                text(xx+dx/2, 32.5, LABELS[col], 7.2, True)
                text(xx+dx/2, 43, str(counts[label]), 7.0, color=muted)
                values = means[:, col, j]
                for row, value in enumerate(values):
                    y = start + row*dy + (2.0 if row else 0)
                    bg = scales[i](value)
                    box(xx+.25, y+.25, dx-.5, dy-.5, bg)
                    value_label = "<0.001" if 0 < value < .001 else f"{value:.3f}"
                    text(xx+dx/2, y+dy/2, value_label, (6.0 if wide else 6.65) if value_label[0]=="<" else 7.0,
                         value == max(values), foreground(bg))
    # A shared absolute scale preserves differences between tasks and strata.
    y = start + len(METHODS)*dy + 12.3
    x, width_pt = 123, 200
    for k, scale in enumerate(scales):
        cy=y-1.2+7.2*k
        text(x-7, cy, scale.name, 6.8, True, accents[k], "right")
        for step in range(250):
            box(x+step*width_pt/250, cy-2.7, width_pt/250+.75, 5.4, scale(step/249))
    text(x-43, y+2.4, "Mean score", 7.2, True, align="right")
    for tick in np.linspace(0, 1, 6):
        text(x+tick*width_pt, y+14.5, f"{tick:.1f}", 6.7, color=muted)
    text(x+width_pt+18, y+2.4, "Bold", 7.2, True, align="left")
    text(x+width_pt+(39 if wide else 36), y+2.4, "marks the highest mean", 7.2, align="left")
    fig.canvas.draw()
    for label in ax.texts:
        bounds = label.get_window_extent()
        assert fig.bbox.contains(*bounds.min) and fig.bbox.contains(*bounds.max), label
    for fmt, opts in [("pdf", {}), ("svg", {}), ("png", {"dpi": 300}),
                      ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
        fig.savefig(ROOT / f"SupplementaryFig3.{fmt}", **opts)
    plt.close(fig)


if __name__ == "__main__":
    draw(summarize())
