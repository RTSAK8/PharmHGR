"""Rebuild the aggregate figure and table data from the nine input CSV files."""
from pathlib import Path
import csv, json, sys
from collections import defaultdict
import numpy as np
here=Path(sys.argv[2])
here.mkdir(parents=True, exist_ok=True)
source=Path(sys.argv[1])
def read(name):
    with (source/(name+'.csv')).open(encoding='utf-8-sig',newline='') as s:
        rows=csv.reader(s); next(rows)
        for r in rows:yield tuple(i.strip() for i in r)
vocab=[]; sizes=[]; tiles=[]
for name in ('drug','gene','disease'):
    rr=list(read(name+'_embeddings'))
    ids=set(r[0] for r in rr)
    assert len(ids)==len(rr)
    vocab.append(ids); sizes.append(f'{len(rr):,} × {len(rr[0])-1:,}')
    a=np.array([r[1:9] for r in rr[:5]],float)
    tiles.append(np.round((a-a.min())/np.ptp(a),3).tolist())
def eligible(t):return all(x in v for x,v in zip(t,vocab))
A,B=[list(read(n)) for n in ['triplets','drugbank_triplets']]
a,b=[set(filter(eligible,x)) for x in (A,B)]
assert (len(A),len(a),len(B),len(b),len(a&b))==(1192,1184,150,73,22)
example=[('DB00758','CYP2C19','5542'),('DB00758','CYP2C9','5542'),('DB00758','CYP2C19','4995')]
assert set(example)<=a
def query_counts(t,k):
    q=defaultdict(set)
    for r in t:q[r[0],r[3-k]].add(r[k])
    return len(q),sum(len(s)>1 for s in q.values())
with (here/'dataset_distribution.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n'); w.writerow(['collection','distinct_triplets','drugs','genes','diseases','gene_queries','multi_gene','disease_queries','multi_disease'])
    for key,t in [('PharmGKB',a),('DrugBank (mapped)',b),('DrugBank only',b-a),('Combined',a|b)]:
        w.writerow([key,len(t),*[len(v) for v in map(set,zip(*t))],*query_counts(t,1),*query_counts(t,2)])
    w.writerow(['Full feature vocabulary','',*map(len,vocab),'','','',''])
edges=[]
for file,i,j in [('drug_drug',0,0),('drug_protein',0,1),('ppi',1,1),('protein_disease',1,2)]:
    pairs=set()
    for x,y,*_ in read(file):
        if x in vocab[i] and y in vocab[j] and (i!=j or x!=y):
            pairs.add((x,y) if i!=j or x<y else (y,x))
    edges.append(len(pairs))
assert edges==[15453,1782,1142,1422]
data=dict(sizes=sizes,feature_tiles=tiles,edges=edges,examples=example,original_rows=[len(A),len(B)],overlap=len(a&b))
(here/'overview_data.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
print(sizes,edges)
