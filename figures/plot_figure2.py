"""Render Figure 2 using v12 seed summaries. No model fitting or scoring."""
from pathlib import Path
import csv
import sys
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
# The full model uses the task colour. Baselines retain distinct marks, line patterns and numbers.
colors = ['#9EADB8','#405569','#87A4BB','#516D83','#A9B8C3','#29435A','#67859F','#B1BFCA','#476079','#81939F','#B23A3E']
task_colors=['#B23A3E','#205EA2']
symbols = ['o','<','>','^','s','D','v','P','X','*','o']
styles = [(0,(4,2)),(0,(5,2,1,2)),(0,(1.2,2)),(0,(4,1.6)),(0,(3,2,1,2)),(0,(5,2)),(0,(5,2,1,2)),(0,(1.4,2)),(0,(3.5,2)),(0,(6,1.8,1,1.8)),'-']
ink='#182C3F'
muted='#506477'
grid='#DEE6EE'
outline='#728893'
accent=ink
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
    pad=18 if font=='DejaVu Sans' else 0
    line(131+pad,y+.2,W-[51,97][i]-pad,y+.2,'#A2B5BF',.65)
def recallplot(y,si,ti,height):
    colors[-1]=task_colors[ti]
    symbols[-1]=['o','D'][ti]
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
    ax.tick_params(axis='both',labelsize=6.85,length=1.8,width=.5,pad=2.2,colors=muted)
    ax.tick_params(axis='x',length=1.3,pad=1.1)
    ax.grid(axis='y',lw=.42,color=grid)
    ax.set_axisbelow(True)
    for i,m in enumerate(models):
        vv=[recall[settings[si],tasks[ti],m,k] for k in cutoffs]
        assert 0<=min(vv)<=max(vv)<=ax.get_ylim()[1] and min(np.diff(vv))>=0
        ax.plot(cutoffs,vv,ls=styles[i],lw=1.44 if i==10 else .86,
                color=colors[i],marker=symbols[i],markersize=3.9 if i==10 else 4.3 if i==9 else 2.95,
                markeredgewidth=0,clip_on=False,zorder=4+i)
        if si==0 and i==0:
            ax.plot(1,vv[0],marker='o',ms=3.3,mfc='white',mec=colors[i],mew=.85,zorder=18,clip_on=False)
    if si==0 and ti==1:
        # Keep the archived TF-HNN marker placement on the first cutoff.
        ax.plot(1,recall[settings[si],tasks[ti],'TF-HNN',1],marker='*',ms=4.1,
                mfc=colors[9],mec='white',mew=.25,zorder=19,clip_on=False)
def barrow(y,si,ti):
    accent=colors[-1]=task_colors[ti]
    s,t=settings[si],tasks[ti]
    height=54.8
    letter(si*3+ti, y+2.8)
    text(11.8,y+height/2+2,t,8,'bold',accent,rot=90)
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
        ax.tick_params(axis='y',labelsize=6.85,length=1.8 if j==0 else 0,width=.5,pad=2.7,colors=muted)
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
                text(x0+w*(ix+.62)/11.24,y+height+5.1,str(ix+1),6.7,'bold' if ix==10 else 'normal',accent if ix==10 else muted)
    recallplot(y,si,ti,height)
def method_key(y):
    # Key order is identical to the left-to-right bar order in all columns.
    for i,m in enumerate(models):
        cy=y+i*9.0
        text(W/2-22,cy,str(i+1),6.7,'bold' if i==10 else 'normal',accent if i==10 else muted,'right')
        x=W/2-11.6
        if i==10:
            for j,mark in enumerate(('o','D')):
                xp=x-3.8+7.6*j
                fig.add_artist(Line2D([(xp-3.3)/W,xp/W,(xp+3.3)/W],[1-cy/H]*3,
                    color=task_colors[j],marker=mark,markersize=3.5,markevery=[1],lw=1.2,
                    markeredgewidth=0,transform=fig.transFigure))
        else:
            fig.add_artist(Line2D([(x-6.8)/W,x/W,(x+6.8)/W],[1-cy/H]*3,color=colors[i],marker=symbols[i],
                               markersize=3.6 if i!=9 else 4.8,markevery=[1],lw=1.35 if i==10 else .94,
                               linestyle=styles[i],markeredgewidth=0,transform=fig.transFigure))
        text(W/2-1.4,cy,'R-GCN' if m=='RGCN' else m,7.4,'bold' if i==10 else 'normal',accent if i==10 else ink,'left')
def radar(cx,cy,si,ti):
    accent=colors[-1]=task_colors[ti]
    symbols[-1]=['o','D'][ti]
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
        ax.plot(*path.T,lw=1.22 if i==10 else .70,color=colors[i],ls=styles[i],
            marker=symbols[i],markersize=(3.2 if i==10 else 3.5 if i==9 else 2.25),
            markevery=range(7),markeredgewidth=0,alpha=1 if i==10 else .89,clip_on=False,zorder=4+i)
    for k,(vx,vy) in enumerate(unit):
        ha='center' if k==0 else 'left' if vx>0 else 'right'
        x=cx+(r+6.3)*vx + (4*np.sign(vx) if k in (3,4) else 0)
        y=cy-(r+5.3)*vy+(.6 if k in (3,4) else 0)
        if k==0:
            text(x-2.0,y,metrics[k],6.95,'normal',ink,'right')
            text(x+2.0,y,f'{a[-1,k]:.3f}',6.95,'bold',accent,'left')
        else:
            text(x,y-3.35,metrics[k],6.95,'normal',ink,ha)
            text(x,y+4.1,f'{a[-1,k]:.3f}',6.95,'bold',accent,ha)
    text(cx,cy-60.5,t,8,'bold',accent)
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
    plt.close(fig)
    sys.exit(0)
for ext in ['pdf','svg','png']:
    fig.savefig(root/f'Figure2.{ext}',dpi=320)
fig.savefig(root/'Figure2.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})

# Optional TikZ export. Both manuscripts use the PDF above.
colors[-1]=ink
out=[]
emit=out.append
emit(r"""% PharmHGR Figure 2. Generated from the V12 seed summaries and the original plot.
% Positions use bp from the top left. Task-coloured numbers are the full-model means.
% Requires tikz and its plotmarks library in the main manuscript.
\begingroup
\ignorespaces
\definecolor{phink}{HTML}{1C303B}
\definecolor{phgray}{HTML}{526773}
\definecolor{phgrid}{HTML}{D6E0E5}
\definecolor{phaxis}{HTML}{728893}
\definecolor{phring}{HTML}{9AB0BC}
\definecolor{phDisease}{HTML}{B23A3E}
\definecolor{phGene}{HTML}{205EA2}
\newcommand{\PHfont}[1]{\fontencoding{T1}\fontfamily{phv}\fontseries{m}\fontsize{#1}{9}\selectfont}
\begin{tikzpicture}[x=1bp,y=-1bp,line join=round,line cap=round,
every node/.style={inner sep=0pt,outer sep=0pt,text=phink,font=\PHfont{6.95}},
tick/.style={font=\PHfont{6.85},text=phgray},title/.style={font=\PHfont{8.1}\bfseries},
letter/.style={anchor=west,font=\PHfont{10.5}\bfseries},
axis/.style={draw=phaxis,line width=.48bp},gridline/.style={draw=phgrid,line width=.42bp},
seed/.style={fill=white,fill opacity=.86,draw=phink,line width=.36bp},
value/.style={text=phc11,font=\PHfont{6.95}\bfseries}]
\path[use as bounding box] (0,0) rectangle (518.74016,576);
\clip (0,0) rectangle (518.74016,576);""")
def fmt(x):
 return ('%.4f'%x).rstrip('0').rstrip('.')
def pt(x,y):
 return '('+fmt(x)+','+fmt(y)+')'
marks=['*','triangle*','triangle*','triangle*','square*','diamond*','triangle*','+','x','asterisk','*']
angles=[0,90,-90,0,0,0,180,0,0,0,0]
for i,c in enumerate(colors):
 sym=marks[i]; angle=angles[i]
 dash='solid' if i==10 else 'dash pattern='+' '.join(('on ' if k%2==0 else 'off ')+str(item)+'bp' for k,item in enumerate(styles[i][1]))
 extra='draw=none,line width=0bp,fill opacity=1' if i not in (7,8,9) else 'line width=.96bp,solid,fill opacity=1'
 emit(rf'\definecolor{{phc{i+1}}}{{HTML}}{{{c[1:]}}}')
 emit(rf'\tikzset{{m{i+1}/.style={{color=phc{i+1},mark={sym},mark options={{rotate={angle},{extra}}},{dash}}}}}')
emit(r"""\newcommand{\PHbar}[6]{% method, x, mean, lower and upper coordinates, seed points
\path[fill=phc#1,fill opacity={\ifnum#1=11 .98\else .84\fi}] (#2,0) ++(-5.121,0) rectangle ++(10.242,#3);
#6
\draw[draw=phink,line width=.68bp] (#2,#4)--(#2,#5) (#2,#4)++(-1.65,0)--++(3.3,0) (#2,#5)++(-1.65,0)--++(3.3,0);}
\newcommand{\PHrow}[5]{% y, letter, task, midpoint, maximum
\begin{scope}[shift={(0,#1)}]
\node[letter] at (2,2.8) {#2};
\node[title,text=phc11,rotate=90] at (11.8,29.4) {#3};
\foreach \x/\w in {31/153.5,196.7/153.5,372.5/143.4}{
\foreach \y in {2.60952,28.70476}{\draw[gridline] (\x,\y)--++(\w,0);}
\draw[axis] (\x,0)--(\x,54.8)--++(\w,0);}
\foreach \y/\leftval/\rightval in {54.8/0/0,28.70476/0.5/#4,2.60952/1.0/#5}{
\draw[axis] (31,\y)--++(-1.8,0) (372.5,\y)--++(-1.8,0);
\node[tick,anchor=east] at (26.7,\y) {\leftval};
\node[tick,anchor=east] at (368.6,\y) {\rightval};}
\foreach \x/\k in {379.0182/1,436.9576/5,509.3818/10}{
\draw[axis] (\x,54.8)--++(0,1.3);
\node[tick] at (\x,60.05) {\k};}
\end{scope}}
\newcommand{\PHkey}[3]{% index, method and y
\ifnum#1=11\tikzset{idx/.style={text=phc11,font=\PHfont{6.7}\bfseries},namekey/.style={text=phc11,font=\PHfont{7.4}\bfseries}}\else
\tikzset{idx/.style={text=phgray,font=\PHfont{6.7}},namekey/.style={font=\PHfont{7.4}}}\fi
\node[idx,anchor=east] at (237.37,#3) {#1};
\node[namekey,anchor=west] at (257.97,#3) {#2};
\ifnum#1=11
\draw[phDisease,mark=*,mark indices={2},line width=1.15bp,mark size=1.65bp] plot coordinates {(240.67,#3)(243.97,#3)(247.27,#3)};
\draw[phGene,mark=diamond*,mark indices={2},line width=1.15bp,mark size=1.65bp] plot coordinates {(248.27,#3)(251.57,#3)(254.87,#3)};
\else
\draw[m#1,line width=.94bp,mark size=1.85bp,mark indices={2}] plot coordinates {(240.97,#3)(247.77,#3)(254.57,#3)};\fi}
""")
# Radar means and normalized vertices read back from original Matplotlib axes.
bar_count=seed_count=0
for si in range(2):
 emit('% '+settings[si])
 emit(r'\begin{scope}[shift={(0,'+str(292*si)+')}]')
 emit(r'\node[anchor=west,font=\PHfont{10}\bfseries] at (2,7) {'+['Five-fold cross-validation','Cross-dataset evaluation'][si]+'};')
 emit(r'\node[anchor=east,text=phgray,font=\PHfont{7.6}] at (515.74,7) {'+['PharmGKB',r'PharmGKB $\rightarrow$ DrugBank'][si]+'};')
 emit(r'\draw[draw=phring,line width=.65bp] (131,7.2)--('+['467','421'][si]+',7.2);')
 emit(r'\node[title] at (107.75,23.5) {AUROC};\node[title] at (273.45,23.5) {AUPRC};\node[title] at (444.2,23.5) {Recall@K};')
 for ti,t in enumerate(tasks):
  y=[29.5,96][ti]
  axis=fig.axes[8*si+ti*3+2]
  ticks=[p.get_text() for p in axis.get_yticklabels()]
  emit(r'\begin{scope}\colorlet{phc11}{ph'+t+'}')
  if ti:emit(r'\tikzset{m11/.append style={mark=diamond*}}')
  emit(r'\PHrow{'+str(y)+'}{'+'ABCDEF'[si*3+ti]+'}{'+t+'}{'+ticks[1]+'}{'+ticks[2]+'}')
  emit(r'\begin{scope}[shift={(0,'+fmt(y+54.8)+')}]')
  for j,name in enumerate(metrics[:2]):
   for i,m in enumerate(models):
    e=rows[settings[si],t,m,name];xm=31+165.7*j+153.5*(i+.62)/11.24
    val=float(e['mean']);err=float(e['spread']);f=-54.8/1.05
    assert e['spread_type']==('sample_sd' if si else 'seed_t_halfwidth')
    dots=''
    if si:
     yy=pts[t,m,name];assert len(yy)==5
     seed_count+=len(yy)
     dots=r'\path[seed] '+''.join(pt(xm+o*153.5/11.24,v*f)+' circle(1.072bp)' for o,v in zip(np.linspace(-.27,.27,5),yy))+';'
    bar_count+=1
    emit(r'\PHbar{'+str(i+1)+'}'+''.join('{'+fmt(s)+'}' for s in [xm,f*val,f*(val-err),f*(val+err)])+'{'+dots+'}')
    if ti:
     emit(r'\node['+('tick' if i<10 else 'value')+'] at '+pt(xm,5.25)+' {'+str(i+1)+'};')
  for i,m in enumerate(models):
   a=[z for z in axis.lines if len(z.get_xydata())==3][i]
   c=[pt(372.5+143.4*(x-.55)/9.9,-54.8*v/axis.get_ylim()[1]) for x,v in a.get_xydata()]
   assert len(c)==3
   emit(r'\draw[m'+str(i+1)+',line width='+fmt(a.get_linewidth())+'bp,mark size='+fmt(a.get_markersize()*.5)+'bp] plot coordinates {'+''.join(c)+'};')
   if i==0:mlp=c[0]
  if si==0:emit(r'\draw[fill=white,draw=phc1,line width=.85bp] '+mlp+' circle(1.65bp);')
  emit(r'\end{scope}\end{scope}')
 emit(r'\node[letter] at (2,171.5) {'+'CF'[si]+'};')
 emit(r'\node[title] at (259.37,170.5) {Model};')
 for i,m in enumerate(models):emit(r'\PHkey{'+str(i+1)+'}{'+('R-GCN' if m=='RGCN' else m)+'}{'+str(183+9*i)+'}')
 for ti,cx in enumerate([116.5,W-116.5]):
  a=data(settings[si],tasks[ti])
  rad=fig.axes[8*si+6+ti]
  emit(r'\begin{scope}[shift={'+pt(cx,231)+'}]')
  emit(r'\colorlet{phc11}{ph'+tasks[ti]+'}')
  if ti:emit(r'\tikzset{m11/.append style={mark=diamond*}}')
  emit(r'\node[title,text=phc11] at (0,-60.5) {'+tasks[ti]+'};')
  unit=rad.patches[3].get_xy()[:-1]
  poly='--'.join(pt(vx*44,-vy*44) for vx,vy in unit)+'--cycle;'
  emit(r'\foreach \sc in {.25,.5,.75}{\draw[gridline,scale=\sc] '+poly+'}')
  emit(r'\draw[draw=phring,line width=.55bp] '+poly)
  emit(r'\draw[gridline] '+''.join('(0,0)--'+pt(vx*44,-vy*44) for vx,vy in unit)+';')
  for i,m in enumerate(models):
   lineobj=rad.lines[i+7];c=lineobj.get_xydata()[:-1];assert len(c)==7
   emit(r'\draw[m'+str(i+1)+',line width='+fmt(lineobj.get_linewidth())+'bp,mark size='+fmt(lineobj.get_markersize()*.5)+'bp,'+('fill=phc11,fill opacity=.045' if i==10 else 'opacity=.89')+'] plot coordinates {'+''.join(pt(vx*44,-vy*44) for vx,vy in c)+'}--cycle;')
  for k,(vx,vy) in enumerate(unit):
   x=50.3*vx+(4*np.sign(vx) if k in (3,4) else 0)
   y=-49.3*vy+(.6 if k in (3,4) else 0)
   side='west' if vx>0 else 'east'
   emit(r'\node[anchor='+('east' if k==0 else side)+'] at '+(pt(-2,y) if k==0 else pt(x,y-3.35))+' {'+metrics[k]+'};')
   emit(r'\node[value,anchor='+('west' if k==0 else side)+'] at '+(pt(2,y) if k==0 else pt(x,y+4.1))+' {'+f'{a[-1,k]:.3f}'+'};')
  emit(r'\end{scope}')
 emit(r'\end{scope}')
assert bar_count==88 and seed_count==220
emit(r"""\end{tikzpicture}%
\endgroup%""")
lines='\n'.join(out).splitlines()
rendered='\n'.join(row+'%' if row.startswith((r'\definecolor',r'\newcommand{\PHfont')) else row for row in lines)+'\n'
(root/'Figure2_print.tex').write_text(rendered)
plt.close(fig)
