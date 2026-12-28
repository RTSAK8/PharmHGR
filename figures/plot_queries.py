"""Supplementary Figure 2. Paired dot plots for two query strata. Run next to query.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

dst = Path.cwd()
methods = ['full','MLP','GCN','GraphSAGE','GAT','APPNP','R-GCN','HAN','GRAMA-GCN','GrokFormer','TF-HNN']
df = pd.read_csv(dst/'query.csv').set_index(['task','query','method'])
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(n for n in ('Arial','Liberation Sans','DejaVu Sans') if n in fonts)
mpl.rcParams.update({'font.family':font,'font.size':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
ink,grey = '#182C3F','#506477'
W,H = 174,81
fig = plt.figure(figsize=(W/25.4,H/25.4))
def text(x,y,label,size=7,weight='normal',color=ink,ha='left'):
    fig.text(x/W,1-y/H,label,ha=ha,va='center',weight=weight,color=color,fontsize=size)
for i,task in enumerate(('disease','gene')):
    left = 22 + 77*i
    color=['#B23A3E','#205EA2'][i]
    text(left-2,3.4,'AB'[i],10,'bold')
    text(left+4,3.4,task.title()+' completion',8,'bold',color)
    for q,mark,x in [('Seen','s',left+4),('Unseen','o',left+34)]:
        fig.add_artist(Line2D([(x+0.4)/W],[1-9/H],marker=mark,markersize=4,
                              color=color,mfc='white' if mark=='s' else color,mew=.85,transform=fig.transFigure))
        text(x+2.7,9,f"{q} (n = {int(df.loc[(task,q,'full'),'n']):,})",7,color=color)
    for j,metric in enumerate(('mrr','hit5')):
        x = left + j*38
        text(x+16.6,15,['MRR','Recall@5'][j],7.3,'bold',ha='center')
        ax = fig.add_axes([x/W,6.6/H,33.2/W,57/H])
        tick = np.linspace(0,.8/(i+1),5)
        ax.set(xlim=(-.012,.82/(i+1)),xticks=tick,ylim=(10.6,-.65),yticks=[])
        ax.set_xticklabels(['0','0.2','0.4','0.6','0.8'] if not i else ['0','0.1','0.2','0.3','0.4'])
        ax.tick_params(axis='x',labelsize=6.5,pad=2.8,length=1.8,width=.5,colors=grey)
        for s in ['top','right','left']:
            ax.spines[s].set_visible(False)
        ax.spines['bottom'].set(color='#97A5AA',linewidth=.55)
        ax.axhspan(-.5,.5,color=['#FCF0EF','#EEF5FC'][i],zorder=-3)
        ax.grid(axis='x',lw=.4,color='#D9E2E6')
        for row,method in enumerate(methods):
            a,b = [df.loc[(task,q,method),metric] for q in ('Seen','Unseen')]
            ax.plot([a,b],[row,row],color='#869EA9',lw=1,zorder=2)
            for value,m in [(a,'s'),(b,'o')]:
                ax.plot(value,row,marker=m,mfc='white' if m=='s' else color,mec=color if m=='s' else 'white',mew=.9 if m=='s' else .4,ms=4.8 if not row else 4,zorder=3)
            if i+j == 0:
                ax.text(-.050,row,method if row else 'PharmHGR',va='center',ha='right',transform=ax.get_yaxis_transform(),
                        fontsize=7,weight='normal' if row else 'bold',color=ink)
for ext in ['pdf','svg','png']:
    fig.savefig(dst/f'SupplementaryFig2.{ext}',dpi=320)
