"""Redraw the manuscript's workflow from its vector coordinates and labels."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

ROOT = Path.cwd()
BLUE, RED, SLATE, NAVY = '#205EA2', '#B23A3E', '#526779', '#324F70'
installed = {f.name for f in font_manager.fontManager.ttflist}
font = next(n for n in ('Arial', 'Liberation Sans', 'DejaVu Sans') if n in installed)
mpl.rcParams.update({'font.family':font,
                     'svg.fonttype':'none','pdf.fonttype':42,'lines.scale_dashes':False,
                     'svg.hashsalt':'PharmHGR','path.simplify':False})

def colour(hexcode):
    """Keep the intensity of feature tiles while assigning hues to entity types."""
    if hexcode is None:
        return 'none'
    r,g,b = to_rgb(hexcode)
    if max(r,g,b) == min(r,g,b):
        return hexcode
    if g>r and g>b:
        base = BLUE if b<r+(g-r)*0.54 else NAVY
    elif r>g and r>b:
        base = RED if b>=g else NAVY
    elif b>r>g:
        base = NAVY
    elif b>g>r and (b-g)/(b-r)<.39:
        base = SLATE
    else:
        return hexcode
    light = (max(r,g,b)+min(r,g,b))/2
    ratio = max(0,min(1,(1-light)/.70))
    return to_hex(tuple(1-(1-v)*ratio for v in to_rgb(base)))

def label_colour(t):
    if t['label'] in {'Genes','Gene','CYP2C19','CYP2C9','Rank genes'}:
        return BLUE
    if t['label'] in {'Diseases','Disease','4995','5542','Rank diseases'}:
        return RED
    if t['label'] in {'Drug','Drugs','DB00758'}:
        return SLATE
    return colour(t['ink'])

def draw():
    geo = json.loads((ROOT/'workflow.json').read_text())
    w,h = geo['width'],geo['height']
    fig = plt.figure(figsize=(w/72,h/72),facecolor='white')
    ax = fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
    ax.axis('off')
    for d in geo['paths']:
        path = MplPath(d['vertices'],d['codes'])
        face = colour(d['fill'])
        if d['fill'] == '#7f649d':
            # Restore the three translucent hyperedges in the vector source.
            face = (*to_rgb(face),0.172)
        ax.add_patch(PathPatch(path,facecolor=face,edgecolor=colour(d['stroke']),
                    linewidth=d['width'],capstyle=d['cap'],joinstyle=d['join'],
                    linestyle=(0,d['dashes']) if d['dashes'] else '-'))
    for t in geo['labels']:
        ax.text(*t['xy'],t['label'],ha='left',va='baseline',fontweight='bold' if t['bold'] else 'normal',
                fontsize=t['size']*(.90 if font=='DejaVu Sans' else 1),color=label_colour(t))
    for suffix in ['pdf','svg','png','tiff']:
        opt = {'pil_kwargs':{'compression':'tiff_lzw'}} if suffix=='tiff' else {}
        fig.savefig(ROOT/('Figure1.'+suffix),dpi=600,**opt)
    plt.close(fig)

if __name__=='__main__':
    draw()
