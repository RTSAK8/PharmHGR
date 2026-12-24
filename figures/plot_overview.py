"""Render the PharmHGR workflow with gated fusion, dual decoding and Relation Score from a compact, verified data extract."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as VPath
from matplotlib.patches import PathPatch, Rectangle, Circle, Ellipse, FancyBboxPatch, Polygon
from matplotlib.colors import to_rgb, to_hex
from matplotlib import font_manager

root=Path.cwd()
dat=json.loads((root/'overview_data.json').read_text())
W,H=1208,508
inch=183/25.4
pt=inch*72/W
font=next((n for n in ['Arial','Liberation Sans','DejaVu Sans'] if n in set(f.name for f in font_manager.fontManager.ttflist)),'DejaVu Sans')
mpl.rcParams.update({'font.family':font,'font.size':6.5,'svg.fonttype':'none',
  'pdf.fonttype':42,'ps.fonttype':42,'svg.hashsalt':'PharmHGR2026',
  'axes.linewidth':.5,'savefig.facecolor':'white','lines.solid_capstyle':'round',
  'lines.solid_joinstyle':'round'})
fig=plt.figure(figsize=(inch,inch*H/W),facecolor='white')
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0),aspect='equal')
ax.axis('off')
ink='#1A2630'; muted='#486070'; wire='#566C78'; light='#B7C6CE'
blue='#2362AA'; green='#087966'; coral='#BF4C43'; violet='#72509C'
colors=(blue,green,coral)
def blend(c,amount=0.16,other='#ffffff'):
    return to_hex(np.array(to_rgb(c))*amount+np.array(to_rgb(other))*(1-amount))
def tx(x,y,s,size=14,c=ink,b=False,ha='center',italic=False,z=15):
    return ax.text(x,y,s,color=c,fontsize=size*pt,fontweight='bold' if b else 'normal',
            fontstyle='italic' if italic else 'normal',ha=ha,va='center',linespacing=1.12,zorder=z)
def seg(x,y,X,Y,c=wire,lw=1.65,z=3,ls='-'):
    ax.plot([x,X],[y,Y],lw=lw*pt,color=c,zorder=z,ls=ls)
def ell(x,y,w,h,fc='white',ec='none',lw=1.3,z=6,ang=0):
    ax.add_patch(Ellipse((x,y),w,h,angle=ang,facecolor=fc,edgecolor=ec,lw=lw*pt,zorder=z))
def dot(x,y,r,fc,ec='none',lw=1.2,z=6):ell(x,y,r*2,r*2,fc,ec,lw,z)
def rect(x,y,w,h,fc='white',ec='none',lw=1.1,r=0,z=5):
    if r: a=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor=ec,lw=lw*pt,zorder=z)
    else: a=Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw*pt,zorder=z)
    ax.add_patch(a)
def poly(pts,fc,ec='none',lw=1.3,z=2):
    ax.add_patch(Polygon(pts,closed=True,facecolor=fc,edgecolor=ec,lw=lw*pt,joinstyle='round',zorder=z))
def stroke(pts,c=wire,lw=1.9,fc='none',z=4,dash=False):
    v=VPath(pts,[1]+[4]*(len(pts)-1))
    ax.add_patch(PathPatch(v,fc=fc,ec=c,lw=lw*pt,capstyle='round',joinstyle='round',zorder=z,linestyle=(0,(2.8,2.2)) if dash else '-'))
def head(x,y,dx,dy,c=wire,w=8,z=5):
    end=np.array([x,y]); d=np.array([dx,dy])/np.hypot(dx,dy)
    h=np.array([-d[1],d[0]])
    poly([end,end-1.22*w*d+.56*w*h,end-1.22*w*d-.56*w*h],c,z=z)
def arr(x,y,X,Y,c=wire,lw=2,w=8,z=4,dash=False):
    length=np.hypot(X-x,Y-y); m=1-w/length
    seg(x,y,x+(X-x)*m,y+(Y-y)*m,c,lw,z,'--' if dash else '-')
    head(X,Y,X-x,Y-y,c,w,z+1)
def curve(pts,c=wire,lw=2.1,w=8,z=3):
    a,b,d,e=np.array(pts,dtype=float)
    u=(e-d)/np.linalg.norm(e-d)
    stroke([a,b,d,e-u*w],c,lw,z=z)
    head(*e,*u,c,w,z+1)
def symbol(x,y,r,k,z=10):
    c=colors[k]; sw=max(1.1,r*.091)
    def at(a,b):return (x+a*r,y+b*r)
    def ln(a,b,u,v,w=1,cc=c):seg(*at(a,b),*at(u,v),cc,sw*w,z+1)
    def ring(a,b,r0):
        return [(x+(a+r0*np.cos(t))*r,y+(b+r0*np.sin(t))*r) for t in np.arange(6)*np.pi/3+np.pi/6]
    if k==0:
        for a,b in [(-.36,.10),(.32,-.29)]:
            poly(ring(a,b,.393),blend(c,.065),c,sw,z)
        for a,b,i in [(-.36,.1,0),(-.36,.1,2),(-.36,.1,4),(.32,-.29,2)]:
            p=ring(a,b,.27);seg(*p[i],*p[(i+1)%6],c,sw*.7,z+1)
        ln(-.36,.49,-.36,.79);ln(-.36,.79,-.66,.96)
        ln(.66,-.10,.94,.06);ln(.32,-.68,.32,-.96)
        if r>19:
            for a,b in [(-.66,.96),(.94,.06),(.32,-.96)]:dot(*at(a,b),sw*1.42,c,'white',.5,z+3)
    elif k==1:
        s=np.linspace(-1,1,100)
        f=lambda a:np.cos(a*np.pi*1.22)
        def dna(a,di):return at(di*.53*f(a)+a*.38,.86*a-di*.205*f(a))
        for u in np.linspace(-.96,.96,13 if r>18 else 8):
            seg(*dna(u,-1),*dna(u,1),blend(c,.65),sw*.86,z)
        for v in [1,-1]:
            ax.plot(*np.array([dna(u,v) for u in s]).T,color=c if v==1 else blend(c,.78),lw=sw*1.35*pt,zorder=z+1)
    else:
        # Schematic cell group with irregular membranes and prominent nuclei.
        for a,b,s,phi in [(-.08,-.44,.52,.4),(.43,.22,.50,1.7),(-.37,.24,.57,.7)]:
            t=np.linspace(0,2*np.pi,58)
            rho=s*(1+.07*np.sin(t*5+phi)+.034*np.cos(t*3))
            pts=[at(u,v) for u,v in zip(a+rho*np.cos(t),b+rho*np.sin(t))]
            poly(pts,blend(c,.13),c,sw*.78,z)
            ell(*at(a-.02,b-.025),.82*s*r,.72*s*r,blend(c,.72),c,sw*.4,z+2,18)
            if r>18:
                for j in range(6):
                    aa,bb=at(a+s*.71*np.cos(j+phi),b+s*.71*np.sin(j+phi))
                    dot(aa,bb,r*.032,blend(c,.65),z=z+3)
                dot(*at(a-.07,b-.09),r*.045,'white',z=z+3)
def node(x,y,k,r=16,z=7):
    dot(x,y,r,'white',colors[k],1.65,z)
    symbol(x,y,r*.70,k,z+1)
def card(x,y,k):
    c=colors[k]
    for d in (10,5,0):
        rect(x-39-d,y-30-d,78,62,'white' if not d else blend(c,(d/10)*.14),blend(c,.74),1.25,6,5+(10-d)/5)
    symbol(x,y-1,25,k)
def mat(x,y,k,w=58,h=42):
    c=colors[k]; cells=np.array(dat['feature_tiles'][k]); m,n=cells.shape
    for j in [2,1,0]:
        rect(x-w/2+3*j,y-h/2-3*j,w,h,blend(c,.12) if j else 'white',blend(c,.70),.9,1.7,6-j)
    for (v,u),q in np.ndenumerate(cells):
        dx=(w-4)/n;dy=(h-4)/m
        rect(x-w/2+2+u*dx,y-h/2+2+v*dy,dx-1,dy-1,blend(c,.08+.92*q),z=8)
def vec(x,y,c,n=7,w=50,h=10,shift=0,z=9):
    for i in range(n):rect(x-w/2+i*w/n,y-h/2,w/n-1,h,blend(c,[.92,.38,.68,.22,.52,.77,.35,.67][(i+shift)%8]),z=z)
def db(x,y):
    for i in [1,0,-1]:
        b=y+8*i
        stroke([(x-14,b-4),(x-14,b+3),(x+14,b+3),(x+14,b-4),(x+14,b-1),(x+14,b+1),(x+14,b+4),(x+14,b+11),(x-14,b+11),(x-14,b+4),(x-14,b+1),(x-14,b-1),(x-14,b-4)],wire,1.25,blend(wire,.10),6)
    ell(x,y-12,28,10,'white',wire,1.35,8)
def hull(pts,r,fc,ec):
    q=np.array(pts);cent=q.mean(axis=0);q=q[np.argsort(np.arctan2(*(q-cent).T[::-1]))]
    outer=np.concatenate([p+r*np.stack([np.cos(t),np.sin(t)],axis=1) for p in q for t in [np.linspace(0,np.pi*2,65)]])
    v=sorted(map(tuple,outer))
    def half(P):
        ll=[]
        for p in P:
            while len(ll)>1:
                a,b=ll[-2:]
                if (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])>0:break
                ll.pop()
            ll.append(p)
        return ll
    poly(half(v)[:-1]+half(v[::-1])[:-1],fc,ec,1.25,1)
# One continuous flow. Letters index stages of the same pipeline.
for x,s in [(6,'A'),(282,'B'),(731,'C')]: tx(x,15,s,21,'#101719',True,'left')
for k,y in enumerate([90,252,414]):
    col=colors[k]
    card(60,y,k)
    tx(56,y+51,['Drugs','Genes','Diseases'][k],16,col,True)
    arr(106,y,130,y,wire,1.75,6.7)
    mat(165,y,k)
    tx(165,y+50,dat['sizes'][k],14.5,ink,True)
    mid=252+(k-1)*39
    curve([(202,y),(226,y),(202,mid),(235,mid)],col,1.9,6.3)
tx(165,32,'Fixed features',14,muted,True)
for k in range(3):
    for i in range(3):vec(257,252+(k-1)*39+(i-1)*10,colors[k],5,35,8,i)
tx(254,174,'Projection',14,ink,True)
tx(254,331,'128-d',14,ink,True)
tx(254,348,'vectors',14,muted)
for sign in [-1,1]:
    curve([(280,252),(309,252),(280,252+sign*94),(314,252+sign*94)],wire,2.5,8.8)
dot(280,252,3.1,wire)
# Three recorded examples of multi-answer queries in the source collection.
db(344,25)
tx(368,15,'PharmGKB',15.5,ink,True,'left')
tx(368,35,'1,184 distinct triplets',14,muted,False,'left')
arr(461,49,461,74,violet,1.7,6.5)
tx(472,58,'Training positives',14,violet,True,'left')
N=[(440,196,0),(390,97,2),(497,97,1),(337,158,1),(545,158,2)]
for j,(a,b,d) in enumerate([(0,1,3),(0,1,2),(0,2,4)]):
    q=np.array([N[i][:2] for i in [a,b,d]])
    hull(q,20,(.46,.30,.64,.108),blend(violet,.53))
    center=q.mean(axis=0)
    for p in q:seg(*center,*p,blend(violet,.8),1.7,2)
    poly([center+(0,-5.2),center+(5.2,0),center+(0,5.2),center+(-5.2,0)],violet,z=4)
for x,y,k in N:node(x,y,k,15.8)
for x,y,s,k in [(440,227,'DB00758',0),(352,83,'5542',2),(552,90,'CYP2C19',1),(337,207,'CYP2C9',1),(544,207,'4995',2)]:
    tx(x,y,s,14,colors[k],True)
tx(441,252,'Triplet hypergraph encoder',15.3,violet,True)
# Context graph. Relation counts are from deduplicated undirected pairs.
P=[(332,343,0),(380,304,0),(404,365,1),(450,314,1),(502,364,1),(545,326,2),(454,394,2),(538,402,0),(338,397,1),(498,292,0)]
edges=[(0,1),(0,2),(0,8),(1,2),(1,3),(2,3),(3,4),(4,5),(3,5),(4,6),(2,6),(4,7),(8,2),(1,9),(9,3),(9,4),(2,4)]
def rel(x,y,X,Y,a,b,lw=1.9,z=2):
    col={(0,0):blue,(0,1):'#6985A0',(1,1):green,(1,2):coral}[tuple(sorted((a,b)))]
    seg(x,y,X,Y,col,lw,z,'-' if a==b else (0,(2.7,1.6)))
for i,j in edges:
    x,y,k=P[i];X,Y,t=P[j]
    rel(x,y,X,Y,k,t)
for x,y,k in P:node(x,y,k,13.5)
tx(441,431,'Relational encoder (R-GCN)',15.3,'#166963',True)
for i,(k,l,t) in enumerate([(0,0,'DDI'),(0,1,'DPI'),(1,1,'PPI'),(1,2,'Protein–disease')]):
    x=298+139*(i%2)
    y=461+25*(i//2)
    rel(x,y,x+23,y,k,l,2.3)
    for u,a in [(x,k),(x+23,l)]:dot(u,y,5.2,colors[a],'white',.7,5)
    tx(x+34,y,t,14,ink,False,'left')
    tx(x+(115 if i%2==0 else 179),y,f"{dat['edges'][i]:,}",14,ink,True,'right')
# Both branches contribute a vector for each entity.
for y,up in [(158,0),(344,1)]:
    col=[violet,'#18796D'][up]
    arr(568,y,584,y,col,2,7.0)
    for i in range(3):vec(602,y+(i-1)*12,col,6,31,9,i)
    curve([(619,y),(628,y),(610,252+(up*2-1)*10),(656,252+(up*2-1)*10)],col,2.05,7)
# A shared trainable gate evaluated for each entity, followed by a shared projection.
for k in range(3):
    vec(678,252+(k-1)*16,colors[k],6,39,12,k+1)
tx(681,177,'Gated fusion',15.5,ink,True)
tx(681,198,'Node weights',14,muted)
tx(681,216,'+ projection',14,muted)
tx(671,294,'128-d',14,ink,True)
tx(671,312,'vectors',14,muted)
arr(681,162,681,108,violet,1.8,7.2,dash=True)
tx(681,48,'QCCL',15.4,violet,True)
tx(681,70,'Three query',14,muted)
tx(681,87,'directions',14,muted)

# A raw graph feature path, separate from the embeddings that feed the two heads.
gold='#985706'
pair_path=[(548,410),(596,442),(683,434),(702,376),
           (711,349),(701,308),(715,301),
           (725,296),(743,302),(752,295),
           (765,285),(743,235),(764,235)]
stroke(pair_path,gold,1.95,z=2)
head(771,235,1,0,gold,7.6)
tx(687,457,'Binary relations',14.5,gold,True)
tx(687,478,'before R-GCN',14,muted)

# Separate classification and ranking MLPs take the same triplet as input.
for m,y in enumerate([129,372]):
    sy=252+(2*m-1)*7
    neural=[(704,sy),(764,sy),(702,y),(781,y)]
    if m:stroke(neural,'white',8,z=3)
    curve(neural,wire,2.1,7.8,z=4)
    tx(831,y-62,['Classification MLP','Ranking MLP'][m],15.5,ink,True)
    layers=[[(x,y+o) for o in offsets] for x,offsets in
            [(790,(-31,0,31)),(818,(-39,-13,13,39)),(846,(-24,0,24)),(872,(0,))]]
    for l,r in zip(layers,layers[1:]):
        for v in l:
            for w in r:seg(*v,*w,blend(wire,.68),1.18)
    for j,layer in enumerate(layers):
        for i,(x,yy) in enumerate(layer):
            if j==0:dot(x,yy,5.8,colors[i],'white',.65)
            elif j==3:dot(x,yy,5.8,ink)
            else:dot(x,yy,4.9,'white',wire,1.35)
    arr(880,y,918,y,wire,1.9,7.2)
    dot(932,y,11,'white',gold,1.9)
    seg(926,y,938,y,gold,2.2,9)
    seg(932,y-6,932,y+6,gold,2.2,9)
    sign=m*2-1
    arr(932,y+sign*13,932,y+sign*61,violet,1.8,7.2,dash=True)
    tx(932,y+sign*78,['BCE','FALR'][m],15.4,violet,True)
    if m:tx(923,y+104,'64 sampled competitors',14,muted)

# A single prior-corrected logit enters each head before training and prediction.
rect(775,192,319,86,blend(gold,.055),blend(gold,.50),1.1,8,2)
for x,k in [(801,0),(850,1),(899,2)]:
    node(x,220,k,14,7)
    if k:rel(x-49,220,x,220,k-1,k,2.1,4)
tx(850,247,'Pair indicators',14,ink,True)
tx(850,264,'+ gene log-degrees',14,ink)
arr(918,234,944,234,gold,1.8,6.6)
tx(1014,214,'Relation Score',15.7,gold,True)
tx(1014,236,'Frozen logistic fit',14,ink)
tx(1014,255,'on training rows',14,ink)
arr(932,191,932,143,gold,2,7.7)
arr(932,279,932,358,gold,2,7.7)

# Use the archived PharmGKB example for both queries and a complete triplet.
def triplet(x,y,missing=None):
    example=dat['examples'][0]
    for i in range(3):
        xx=x+71*i
        if i:
            tx(xx-35.5,y,'+',17,muted)
        if i==missing:
            dot(xx,y,15.3,blend(colors[i],.055),colors[i],1.65)
            tx(xx,y,'?',19,colors[i],True)
            label=['','Gene','Disease'][i]
        else:
            node(xx,y,i,15.3)
            label=example[i]
        tx(xx,y+30,label,14,colors[i],True)

# The sigmoid is applied only to the classification logit.
tx(1083,16,'Candidate triplet',15.5,ink,True)
triplet(1012,48)
arr(945,129,986,129,wire,2,7.2)
tx(1023,174,'Sigmoid',14.5,muted,True)
arr(991,155,991,99,wire,1.3,5.8)
arr(991,155,1060,155,wire,1.3,5.8)
s=np.linspace(-5,5,110)
ax.plot(1024+5.9*s,150-43/(1+np.exp(-s)),color=blue,lw=2.5*pt)
arr(1063,129,1090,129,wire,2,7.2)
tx(1143,119,'Triplet score',15.2,ink,True)
tx(1143,140,'[0, 1]',14.6,muted)

# Each candidate replaces the missing entity in a separate task-specific model.
for k,y in enumerate([327,428]):
    col=colors[k+1]
    curve([(945,372),(960,372),(951,y),(977,y)],wire,1.95,7.0)
    n=dat['sizes'][k+1].split(' × ')[0]
    tx(1093,y-30,'Rank '+n+[' genes',' diseases'][k],15.5,col,True)
    triplet(995,y,k+1)
    arr(1155,y,1170,y,wire,1.8,6.2)
    for j,w in enumerate(((32,23,15),(32,26,13))[k]):
        rect(1173,y-15+j*11,w,8,blend(col,[.96,.75,.54][j]),r=1.4)
arr(1005,490,1041,490,violet,1.8,7.2,dash=True)
tx(1050,490,'Training losses',14,violet,True,'left')

for fmt,options in [('pdf',{}),('svg',{}),('png',dict(dpi=300)),
                    ('tiff',dict(dpi=600,pil_kwargs={'compression':'tiff_lzw'}))]:
    fig.savefig(root/f'Figure1.{fmt}',**options)
plt.close(fig)
