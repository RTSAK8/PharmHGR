"""Render Figure 2 using v12 seed summaries. No model fitting or scoring."""
from pathlib import Path
import csv, sys
from collections import defaultdict
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

root = Path.cwd()
models = ['MLP','GCN','GraphSAGE','GAT','APPNP','RGCN','HAN','GRAMA-GCN','GrokFormer','TF-HNN','PharmHGR']
metrics = ['AUROC','AUPRC','F1','MRR','Hit@3','Hit@5','Recall@10']
settings = ['Cross-validation','Cross-dataset']
tasks = ['Disease','Gene']
# Match the method colours and symbols in the neighbouring archived figures.
colors = ['#945D47','#E78530','#BD9411','#26934B','#31AAB6','#7352A1','#C65195','#146DA9','#34457E','#00877E','#D61E3B']
symbols = ['o','<','>','^','s','D','v','P','X','*','o']
styles = [(0,(4,2)),(0,(5,2,1,2)),(0,(1.2,2)),(0,(4,1.6)),(0,(3,2,1,2)),(0,(5,2)),(0,(5,2,1,2)),(0,(1.4,2)),(0,(3.5,2)),(0,(6,1.8,1,1.8)),'-']
ink='#1C303B'
muted='#526773'
grid='#D6E0E5'
outline='#728893'
accent=colors[-1]
fontnames={f.name for f in font_manager.fontManager.ttflist}
font=next(n for n in ('Arial','Liberation Sans','DejaVu Sans') if n in fontnames)
mpl.rcParams.update({'font.family':font,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'svg.hashsalt':'PharmHGR-2','figure.facecolor':'white','savefig.facecolor':'white',
                     'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','font.size':6.5,
                     'axes.unicode_minus':True,'text.color':ink,'axes.edgecolor':outline})
with (root/'figure2_means.csv').open() as f:
    rows={(r['setting'],r['task'],r['method'],r['metric']):r for r in csv.DictReader(f)}
assert len(rows)==308
with (root/'figure2_recall.csv').open() as f:
    recall={(r['setting'],r['task'],r['method'],int(r['K'])):float(r['mean_recall'])
            for r in csv.DictReader(f)}
assert len(recall)==132
pts=defaultdict(list)
with (root/'figure2_displayed_points.csv').open() as f:
    for r in csv.DictReader(f):
        pts[r['task'],r['method'],r['metric']].append(float(r['score']))
def data(s,t):
    return np.array([[float(rows[s,t,m,q]['mean']) for q in metrics] for m in models])
W=183/25.4*72
H=576
fig=plt.figure(figsize=(W/72,H/72))
def axes(x,y,w,h):
    return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def text(x,y,s,size=7,weight='normal',c=ink,ha='center',rot=0):
    return fig.text(x/W,1-y/H,s,va='center',ha=ha,fontsize=size,color=c,fontweight=weight,rotation=rot)
def line(x,y,x2,y2,c=grid,lw=.55):
    fig.add_artist(Line2D((x/W,x2/W),(1-y/H,1-y2/H),color=c,lw=lw,transform=fig.transFigure))
def letter(i,y):
    text(2,y,'ABCDEF'[i],10.5,'bold','#111E26','left')
def section(y,i):
    title=['Five-fold cross-validation','Cross-dataset evaluation'][i]
    right=['PharmGKB','PharmGKB → DrugBank'][i]
    text(2,y,title,10,'bold',ha='left')
    text(W-3,y,right,7.6,'normal',muted,'right')
    line(131,y+.2,W-[51,97][i],y+.2,'#A2B5BF',.65)
def recallplot(y,si,ti,height):
    x,w=372.5,143.4
    if ti==0:text(x+w/2,y-6.0,'Recall@K',8.1,'bold')
    ax=axes(x,y,w,height)
    for side in ['top','right']:ax.spines[side].set_visible(False)
    for side in ['bottom','left']:ax.spines[side].set_linewidth(.48)
    ticks=[0,.5,1.] if ti==0 else ([0,.35,.7] if si else [0,.15,.3])
    ax.set_ylim(0,ticks[-1]*1.05)
    ax.set_yticks(ticks,labels=['0']+[f'{v:.1f}' if v not in (.15,.35) else f'{v:.2f}' for v in ticks[1:]])
    cutoffs=[1,5,10]
    ax.set_xlim(.55,10.45)
    ax.set_xticks(cutoffs)
    ax.tick_params(axis='both',labelsize=6.2,length=1.8,width=.5,pad=2.2,colors=muted)
    ax.tick_params(axis='x',length=1.3,pad=1.1)
    ax.grid(axis='y',lw=.42,color=grid)
    ax.set_axisbelow(True)
    for i,m in enumerate(models):
        vv=[recall[settings[si],tasks[ti],m,k] for k in cutoffs]
        assert 0<=min(vv)<=max(vv)<=ax.get_ylim()[1] and min(np.diff(vv))>=0
        ax.plot(cutoffs,vv,ls=styles[i],lw=1.42 if i==10 else .78,
                color=colors[i],marker=symbols[i],markersize=3.9 if i==10 else 4.3 if i==9 else 2.95,
                markeredgewidth=0,clip_on=False,zorder=4+i)
        if si==0 and i==0:
            ax.plot(1,vv[0],marker='o',ms=3.3,mfc='white',mec=colors[i],mew=.85,zorder=18,clip_on=False)
    if si==0 and ti==1:
        # Keep the archived TF-HNN marker placement on the first cutoff.
        ax.plot(1,recall[settings[si],tasks[ti],'TF-HNN',1],marker='*',ms=4.1,
                mfc=colors[9],mec='white',mew=.25,zorder=19,clip_on=False)
def barrow(y,si,ti):
    s,t=settings[si],tasks[ti]
    height=54.8
    letter(si*3+ti, y+2.8)
    text(11.8,y+height/2+2,t,8,'bold',ink,rot=90)
    vals=data(s,t)
    for j,name in enumerate(metrics[:2]):
        x0=31+165.7*j
        w=153.5
        ax=axes(x0,y,w,height)
        if ti==0:text(x0+w/2,y-6.0,name,8.1,'bold')
        ax.set_xlim(-.62,10.62)
        ax.set_ylim(0,1.05)
        ax.set_axisbelow(True)
        for side in ['top','right']:ax.spines[side].set_visible(False)
        for side in ['bottom','left']:ax.spines[side].set_linewidth(.48)
        ax.set_yticks([0,.5,1.])
        ax.set_yticklabels(['0','0.5','1.0'] if j==0 else [])
        ax.tick_params(axis='y',labelsize=6.2,length=1.8 if j==0 else 0,width=.5,pad=2.7,colors=muted)
        ax.set_xticks([])
        ax.grid(axis='y',lw=.42,color=grid)
        for ix,m in enumerate(models):
            entry=rows[s,t,m,name]
            value=vals[ix,j]
            c=colors[ix]
            ax.bar(ix,value,width=.75,facecolor=c,edgecolor='none',alpha=.84 if ix!=10 else .98,zorder=2)
            if entry['spread']:
                err=float(entry['spread'])
                assert entry['spread_type']==('sample_sd' if si else 'seed_t_halfwidth')
                ax.errorbar(ix,value,yerr=err,lw=.68,ecolor=ink,capthick=.72,capsize=1.65,fmt='none',zorder=5)
            if si:
                yy=pts[t,m,name]
                assert len(yy)==int(entry['n_runs'])
                ax.scatter(ix+np.linspace(-.27,.27,len(yy)),yy,s=4.6,color='white',alpha=.86,edgecolors=ink,linewidths=.36,zorder=4)
            if ti==1:
                text(x0+w*(ix+.62)/11.24,y+height+5.1,str(ix+1),6,'bold' if ix==10 else 'normal',accent if ix==10 else muted)
    recallplot(y,si,ti,height)
def method_key(y):
    # Key order is identical to the left-to-right bar order in all columns.
    for i,m in enumerate(models):
        cy=y+i*9.0
        text(W/2-22,cy,str(i+1),6,'bold' if i==10 else 'normal',accent if i==10 else muted,'right')
        x=W/2-11.6
        fig.add_artist(Line2D([(x-6.2)/W,x/W,(x+6.2)/W],[1-cy/H]*3,color=colors[i],marker=symbols[i],
                               markersize=3.6 if i!=9 else 4.8,markevery=[1],lw=1.25 if i==10 else .82,
                               linestyle=styles[i],markeredgewidth=0,transform=fig.transFigure))
        text(W/2-1.4,cy,m,6.65,'bold' if i==10 else 'normal',accent if i==10 else ink,'left')
def radar(cx,cy,si,ti):
    t=tasks[ti]
    a=data(settings[si],t)
    r=44.0
    ax=axes(cx-r,cy-r,2*r,2*r)
    ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_axis_off()
    theta=np.pi/2-2*np.pi*np.arange(7)/7
    unit=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    for k in (0.25,.5,.75,1):
        ax.add_patch(Polygon(unit*k,fill=False,closed=True,edgecolor=('#9AB0BC' if k==1 else '#CEDBE1'),lw=.55 if k==1 else .4,clip_on=False))
    for ux,uy in unit:
        ax.plot([0,ux],[0,uy],color='#B8CBD3',lw=.4,clip_on=False)
    # Extend only the original limits exceeded by v12. Show the duplicated
    # five-position recovery axis once, on the Hit@5 scale.
    low,high = [
        [([.45,.38,.35,0,0,0,0],[.95,.90,.82,.62,.72,.75,.80]),
         ([.45,.36,.34,0,0,0,0],[.82,.63,.57,.15,.17,.21,.29])],
        [([.45,.36,.34,0,0,0,0],[.97,.93,.89,.70,.85,.85,.90]),
         ([.45,.36,.34,0,0,0,0],[.98,.93,.88,.33,.40,.46,.62])]][si][ti]
    ratio = (a-low)/(np.array(high)-low)
    assert np.min(ratio)>=0 and np.max(ratio)<=1
    for i,m in enumerate(models):
        co=ratio[i,:,None]*unit
        path=np.vstack([co,co[0]])
        if i==10:ax.fill(*co.T,facecolor=accent,edgecolor='none',alpha=.045,zorder=3,clip_on=False)
        ax.plot(*path.T,lw=1.18 if i==10 else .63,color=colors[i],ls=styles[i],
            marker=symbols[i],markersize=(3.2 if i==10 else 3.5 if i==9 else 2.25),
            markevery=range(7),markeredgewidth=0,alpha=1 if i==10 else .89,clip_on=False,zorder=4+i)
    for k,(vx,vy) in enumerate(unit):
        ha='center' if k==0 else 'left' if vx>0 else 'right'
        x=cx+(r+6.3)*vx + (4*np.sign(vx) if k in (3,4) else 0)
        y=cy-(r+5.3)*vy+(.6 if k in (3,4) else 0)
        if k==0:
            text(x-2.0,y,metrics[k],6.6,'normal',ink,'right')
            text(x+2.0,y,f'{a[-1,k]:.3f}',6.6,'bold',accent,'left')
        else:
            text(x,y-3.15,metrics[k],6.55,'normal',ink,ha)
            text(x,y+4,f'{a[-1,k]:.3f}',6.55,'bold',accent,ha)
    text(cx,cy-60.5,t,8,'bold')
for si in range(2):
    base=si*292
    section(base+7,si)
    barrow(base+29.5,si,0)
    barrow(base+96,si,1)
    letter(si*3+2,base+171.5)
    text(W/2,base+170.5,'Model',7.65,'bold')
    method_key(base+183)
    for ti,cx in enumerate([116.5,W-116.5]):
        radar(cx,base+231,si,ti)
if '--preview' in sys.argv:
    fig.savefig(sys.argv[-1],dpi=190)
else:
    for ext,opts in [('pdf',{}),('svg',{}),('png',dict(dpi=300)),('tiff',dict(dpi=600,pil_kwargs={'compression':'tiff_lzw'}))]:
        fig.savefig(root/('Figure2.'+ext),**opts)
plt.close(fig)
