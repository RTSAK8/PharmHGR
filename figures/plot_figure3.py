"""Plot matched ablations from the v12 data with Python and Matplotlib."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path.cwd()
METRICS = {"auroc": "AUROC", "auprc": "AUPRC", "mrr": "MRR", "hit5": "Recall@5"}
COMPONENTS = {"no_hg": "Hypergraph", "no_score": "Relation Score"}
SETTINGS = ["cv", "transfer"]
SEEDS = {"disease": [2101, 2203, 2309, 2411, 2521], "gene": [3001, 3109, 3203, 3307, 3413]}
INDEX = ["setting", "task", "fold", "seed"]
SPLITS = {"cv": [1, 2, 3, 4, 5], "transfer": [0]}


def summarize(path, out):
    data = pd.read_csv(path, float_precision="round_trip")
    arms = ["full", *COMPONENTS]
    data = data.loc[data.arm.isin(arms), INDEX + ["arm", "split"] + list(METRICS)].copy()
    assert len(data) == 180 and not data.duplicated(INDEX+["arm"]).any()
    assert data.groupby(["setting", "task", "fold"]).split.nunique().eq(1).all()
    assert data.groupby(INDEX).arm.nunique().eq(3).all()
    assert data[list(METRICS)].apply(lambda x: x.between(0, 1)).all().all()
    data = data.sort_values(INDEX + ["arm"])
    if path.resolve() != (out / "evaluations.csv").resolve():
        data.to_csv(out / "evaluations.csv", index=False)
    values = data.set_index(INDEX+["arm"]).sort_index()
    summary, contrasts = [], []
    for arm in COMPONENTS:
        for setting in SETTINGS:
            for task, seeds in SEEDS.items():
                scores = {}
                for model in ("full", arm):
                    # Average the same five folds per seed. Transfer has one test set.
                    stack = [[values.loc[(setting, task, fold, seed, model), list(METRICS)]
                              for fold in SPLITS[setting]] for seed in seeds]
                    scores[model] = np.array(stack, dtype=float).mean(axis=1)
                delta = 100 * (scores["full"]-scores[arm])
                for j, metric in enumerate(METRICS):
                    group = dict(setting=setting, task=task, variant=arm, metric=metric)
                    a, b, d = scores["full"][:,j], scores[arm][:,j], delta[:,j]
                    for seed, v1, v2, v3 in zip(seeds, a, b, d):
                        contrasts.append(dict(**group, seed=seed, full=v1, ablated=v2, difference_pp=v3))
                    summary.append(dict(**group, full_mean=a.mean(), full_sd=a.std(ddof=1),
                                   ablated_mean=b.mean(), ablated_sd=b.std(ddof=1),
                                   difference_pp=d.mean(), paired_sd_pp=d.std(ddof=1)))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "source_data.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "seed_differences.csv", index=False)
    return summary.set_index(["variant", "setting", "task", "metric"])


def configure():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    face = next(f for f in ["Arial", "Liberation Sans", "DejaVu Sans"] if f in installed)
    mpl.rcParams.update({"font.family": face, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "pharmhgr-fig3-ablations",
                         "font.size": 7.0, "lines.solid_capstyle": "round",
                         "axes.linewidth": 0.55, "figure.facecolor": "white"})


def export(fig, out, draft):
    for ext in (["png"] if draft else ["pdf","svg","png","tiff"]):
        kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext=="tiff" else {}
        if ext == "pdf":
            kwargs["metadata"] = {"Title":"PharmHGR component ablations","CreationDate":None}
        if ext == "svg":
            kwargs["metadata"] = {"Date":None}
        fig.savefig(out/("Figure3."+ext), dpi=600 if ext=="tiff" else (200 if draft else 320),
                    facecolor="white", **kwargs)
    plt.close(fig)


INK, MUTED, GRID, RULE = '#182C3F', '#506477', '#DEE6EE', '#A8B8C7'
TASKS = {'disease': ('#B23A3E', 'o', 4.4), 'gene': ('#205EA2', 'D', 3.75)}
# Each column has one fixed scale for all eight rows. Domains include the entire SD.
SCALES = {'auroc':(-2, 4.5, [-2,0,2,4]), 'auprc':(-4,9,[-4,0,4,8]),
          'mrr':(-8,18,[-8,0,8,16]), 'hit5':(-12,27,[-12,0,12,24])}


def draw(data):
    configure()
    W, H = 183 / 25.4 * 72, 184
    fig = plt.figure(figsize=(W/72,H/72))
    ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0))
    ax.set_axis_off()

    def text(x,y,s,size=7.3,c=INK,bold=False,align="left"):
        return ax.text(x,y,s,ha=align,va="center",fontsize=size,color=c,
                       fontweight="bold" if bold else "normal",zorder=10)
    def line(x,y,u,v,c=GRID,width=.48,z=1,ls='-'):
        ax.plot([x,u],[y,v],c=c,lw=width,zorder=z,ls=ls,solid_capstyle='butt')

    # Direct labels replace the duplicated legends and panel headings.
    xoffset = 146
    step = (W-xoffset)/4
    span = step-37
    rows = [36, 51, 69, 84, 104, 119, 137, 152]
    for x,label in [(2,'Evaluation'),(56,'Task'),(96,'Ablation')]:
        text(x,11.8,label,7.6,bold=True)
    for j, (metric,label) in enumerate(METRICS.items()):
        x0 = xoffset+step*j
        text(x0+step/2,6.6,label,8.4,INK,True,'center')
        lo,hi,ticks = SCALES[metric]
        def X(value):
            return x0+8.3+span*(value-lo)/(hi-lo)
        for t in ticks:
            x=X(t)
            text(x,18.7,str(t).replace('-','−'),6.45,MUTED if t else INK,not t,'center')
            line(x,26,x,161,'#8091A2' if not t else GRID,.74 if not t else .38,2)
        text(x0+step-12.2,18.7,'Mean Δ',6.45,MUTED,False,'center')
    line(1,25,W-1,25,RULE,.68)
    line(1,94,W-1,94,RULE,.68)
    line(1,163,W-1,163,RULE,.68)
    for y in (60,128):
        line(55,y,W-1,y,GRID,.6)
    for a,setting in enumerate(SETTINGS):
        cy=(rows[4*a]+rows[4*a+3])/2
        text(2,cy-5.2,['Five-fold CV','Cross-dataset'][a],7.5,bold=True)
        text(2,cy+5.6,['PharmGKB','DrugBank'][a],6.95,MUTED)
        for b,(task,(colour,mark,ms)) in enumerate(TASKS.items()):
            ix=4*a+2*b
            text(56,(rows[ix]+rows[ix+1])/2,task.title(),7.65,colour,True)
            for k,(variant,title) in enumerate(COMPONENTS.items()):
                y=rows[ix+k]
                text(96,y,title,7.1)
                for j,metric in enumerate(METRICS):
                    row=data.loc[variant,setting,task,metric]
                    d,e=row.difference_pp,row.paired_sd_pp
                    lo,hi,_=SCALES[metric]
                    assert lo < d-e <= d+e < hi
                    offset=xoffset+step*j
                    a1,m,a2=offset+8.3+span*(np.array([d-e,d,d+e])-lo)/(hi-lo)
                    line(a1,y,a2,y,colour,1.08,4)
                    for v in (a1,a2):
                        line(v,y-2.15,v,y+2.15,colour,.88,4)
                    ax.plot(m,y,marker=mark,mec='white',mew=.45,ms=ms,mfc=colour,
                            zorder=6,ls='none')
                    text(offset+step-3.0,y,f'{d:+.2f}'.replace('-','−'),7.12,colour,True,'right')
    text(2,174.5,'Δ score (points) = 100 × (full model − ablated model)',7.1,INK,True)
    text(W-1.5,174.5,'Mean ± 1 SD across five paired seeds',7.05,MUTED,False,'right')
    fig.canvas.draw()
    boxes=[t.get_window_extent() for t in ax.texts]
    for j,box in enumerate(boxes):
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), ax.texts[j]
        assert not any(box.overlaps(b) for b in boxes[:j]), ax.texts[j]
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--draft", action="store_true", help="Write only a preview PNG and CSV files")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    export(draw(summarize(args.runs, args.out)), args.out, args.draft)
