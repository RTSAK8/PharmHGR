"""Plot matched ablations from the v12 data with Python and Matplotlib."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle, Polygon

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


INK, MUTED, ZERO, PALE = "#1C303B", "#465E6E", "#7B909B", "#DDE5E9"
COLORS = ["#6D4B9F", "#AB541A"]
LIGHT = ["#C7B7E2", "#F0C192"]



def draw(data):
    configure()
    W, H = 183., 104.3
    fig = plt.figure(figsize=(W/25.4, H/25.4))
    ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0), aspect="equal")
    ax.set_axis_off()

    def text(x,y,s,size=7.1,c=INK,bold=False,align="left"):
        return ax.text(x,y,s,ha=align,va="center",fontsize=size,color=c,
                       fontweight="bold" if bold else "normal",zorder=12,linespacing=1.06)

    def line(x,y,u,v,c=PALE,width=.5,z=1):
        ax.plot([x,u],[y,v],c=c,lw=width,zorder=z)

    def glyph(x,y,k):
        c=COLORS[k]
        pts=np.array([[-2.65,.95],[0,-1.3],[2.65,.95]])
        if k==0:
            ax.add_patch(Polygon([[x-2.65,y+.95],[x,y-1.3],[x+2.65,y+.95]],closed=True,ec=LIGHT[k],fc=LIGHT[k],lw=3,joinstyle="round"))
        else:
            pts[:,1]=0
        for i,(a,b) in enumerate(pts):
            if k==0:
                line(x,y+.18,x+a,y+b,c,.65,3)
            elif i:
                line(x+pts[i-1,0],y,x+a,y,c,.85,3)
            ax.add_patch(Circle((x+a,y+b),.83,ec=c,lw=.75,fc="white",zorder=4))
        if k==0:
            ax.add_patch(Circle((x,y+.18),.45,fc=c,ec="none",zorder=5))

    palette=["#B64B36","#006F61"]
    pale=["#F3BDAB","#8CD0BE"]
    xcols=[12.0, 55.6, 99.2,142.8]
    ticks=[[-2,0,2,4],[-4,0,4,8],[-8,0,8,16],[-10,0,10,20]]
    for p, (arm,title) in enumerate(COMPONENTS.items()):
        y=3.45+p*49.
        col=COLORS[p]
        text(.35,y,"AB"[p],10.7,INK,True)
        glyph(9.6,y,p)
        text(15.2,y,title,9.25,col,True)
        line(41.3 if p else 36,y,181.8 if p else 141,y,"#B9C9D1",.6)
        for ti,tname in enumerate(SEEDS if p==0 else []):
            xx=145.3+ti*21.5
            ax.add_patch(Rectangle((xx,y-1.15),3,2.3,ec=palette[ti],fc=pale[ti],lw=.6))
            ax.plot(xx+1.5,y,marker="o" if ti==0 else "D",mec="white",mew=.35,
                    mfc=palette[ti],ms=3.9 if ti==0 else 3.3,ls="none",zorder=5)
            text(xx+4.5,y,tname.title(),7.0,INK,True)
        text(2.,y+22.,"Δ score (points)",7.05,MUTED).set(rotation=90,ha="center")
        for j,(key,label) in enumerate(METRICS.items()):
            left=xcols[j]
            tks=ticks[j]
            wid=37.7
            height=8.12
            sy=height/abs(tks[0])
            def Y(val):return y+30.1-val*sy
            text(left+wid/2,y+6.25,label,7.9,INK,True,"center")
            for tick in tks:
                line(left,Y(tick),left+wid,Y(tick),ZERO if tick==0 else PALE,.6 if tick==0 else .4,1)
                text(left-1.5,Y(tick),str(tick).replace("-","−"),6.3,MUTED,False,"right")
            for si,setting in enumerate(SETTINGS):
                xc=left+wid*(.245+.51*si)
                text(xc,y+42.7,["Five-fold CV","Cross-dataset"][si],6.72,INK,False,"center")
                for ti,task in enumerate(SEEDS):
                    x=xc + (ti-.5)*8
                    cell=data.loc[(arm,setting,task,key)]
                    d,e=cell.difference_pp,cell.paired_sd_pp
                    assert Y(d+e)>y+9.25 and Y(d-e)<y+38
                    mid=Y(d)
                    ax.add_patch(Rectangle((x-3.15,min(mid,Y(0))),6.3,abs(mid-Y(0)),fc=pale[ti],ec=palette[ti],lw=.47,zorder=2))
                    a,b=Y(d+e),Y(d-e)
                    line(x,a,x,b,palette[ti],.85,4)
                    for end in (a,b):
                        line(x-1.04,end,x+1.04,end,palette[ti],.78,4)
                    ax.plot(x,mid,marker="o" if ti==0 else "D",mec="white",mew=.38,
                            mfc=palette[ti],ms=4.0 if ti==0 else 3.53,zorder=5,ls="none")
                    text(x,a-1.97 if d>0 else b+1.97,f"{d:+.2f}".replace("-","−"),6.60,palette[ti],True,"center").set_bbox(dict(pad=.12,facecolor="white",edgecolor="none"))
    line(.5,98.3,181.8,98.3,"#B9C9D1",.6)
    text(.55,101.8,"Δ score = 100 × (full model − model without the indicated component)",7.0,INK,True)
    text(181.8,101.8,"Mean ± 1 s.d. across five training seeds",7.0,MUTED,False,"right")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--draft", action="store_true", help="Write only a preview PNG and CSV files")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    export(draw(summarize(args.runs, args.out)), args.out, args.draft)
