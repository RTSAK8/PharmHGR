"""Small full-batch graph operators for the fixed PharmHGR vocabulary."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def normalized(a):
    inv=a.sum(-1).clamp_min(1.e-12).rsqrt()
    return inv[:,None]*a*inv[None,:]


def diffusion(w,depth,restart):
    eye=torch.eye(len(w),device=w.device,dtype=w.dtype)
    y=eye
    for _ in range(depth):
        y=(1-restart)*(w@y)+restart*eye
    return y


class Graph:
    """No validation/test arguments. Dense matrices are shared among fits for one fold."""
    def __init__(self,binary,train,sizes):
        idx,typ=(x.cpu() for x in binary)
        n=sum(sizes)
        self.sizes=sizes
        self.train=train.cpu().long()
        rel=torch.zeros(7,n,n)
        rel[typ,idx[1],idx[0]]=1.
        for k,(a,b) in enumerate(((0,1),(0,2),(1,2)),4):
            u,v=self.train[:,a],self.train[:,b]
            rel[k,u,v]=rel[k,v,u]=1.
        assert torch.equal(rel,rel.transpose(1,2))
        self.external=rel[:4].amax(0)
        self.typed=rel/rel.sum(-1,keepdim=True).clamp_min(1)
        self.adj=rel.amax(0).fill_diagonal_(0)
        self.mean=self.adj/self.adj.sum(1,keepdim=True).clamp_min(1)
        self.gcn=normalized(self.adj+torch.eye(n))
        self.cache={}

    def paths(self):
        # Homogeneous one-hop edges and two-hop same-type endpoints via each other type.
        if 'paths' not in self.cache:
            out=[]
            for i,row in enumerate(self.adj.split(self.sizes)):
                channels=[]
                for j,a in enumerate(row.split(self.sizes,dim=1)):
                    if i==j and i==2:
                        continue
                    links=(a if i==j else a@a.T)>0
                    channels.append(links.fill_diagonal_(True))
                out.append(torch.stack(channels))
            self.cache['paths']=out
        return self.cache['paths']

    def appnp(self,depth,alpha):
        key=('ppr',depth,alpha)
        if key not in self.cache:
            self.cache[key]=diffusion(self.gcn,depth,alpha)
        return self.cache[key]

    def spectrum(self):
        if 'eig' not in self.cache:
            a=normalized(self.adj.double())
            values,vecs=np.linalg.eigh(np.eye(len(a))-a.numpy())
            self.cache['eig']=(torch.from_numpy(values).float(),torch.from_numpy(vecs).float())
        return self.cache['eig']


def tf_diffusion(g,depth,alpha,include_external):
    # Incidence clique expansion. Each distinct external pair is a size-two edge.
    n=len(g.adj)
    h=torch.zeros(n,len(g.train))
    h[g.train.T,torch.arange(len(g.train))]=1.
    weights=h@h.T/3
    if include_external:
        a=g.external.clone().fill_diagonal_(0)
        weights+=(a+torch.diag(a.sum(1)))/2
    return diffusion(normalized(weights+torch.eye(n)),depth,alpha)


class Relation(nn.Module):
    """R-GCN. A distinct linear transform after each relation-wise mean."""
    def __init__(self,relations,d):
        super().__init__()
        self.root=nn.Linear(d,d)
        self.weight=nn.Parameter(torch.empty(relations,d,d))
        for w in self.weight:
            nn.init.xavier_uniform_(w)

    def forward(self,x,adj):
        return self.root(x)+torch.bmm(adj@x,self.weight).sum(0)


class Attention(nn.Module):
    """GAT additive attention and head concatenation for an embedding output."""
    def __init__(self,d,heads):
        super().__init__()
        self.heads=heads
        self.project=nn.Linear(d,d,bias=False)
        self.left=nn.Parameter(torch.empty(heads,d//heads))
        self.right=nn.Parameter(torch.empty(heads,d//heads))
        for param in (self.left,self.right,self.project.weight):
            nn.init.xavier_uniform_(param)

    def forward(self,x,adj):
        h=self.project(x).view(len(x),self.heads,-1).transpose(0,1)
        left=(h*self.left[:,None]).sum(-1)
        right=(h*self.right[:,None]).sum(-1)
        a=F.leaky_relu(left[:,:,None]+right[:,None,:],.2)
        a=a.masked_fill(~adj,-torch.inf).softmax(-1)
        return (F.dropout(a,.3,self.training)@h).transpose(0,1).reshape(len(x),-1)


class Semantic(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(d,64),nn.Tanh(),nn.Linear(64,1,bias=False))

    def forward(self,paths):
        w=self.score(paths).mean(dim=1,keepdim=True).softmax(dim=0)
        return (paths*w).sum(0)


class HAN(nn.Module):
    def __init__(self,g,heads,d=128):
        super().__init__()
        self.sizes=g.sizes
        self.layers=nn.ModuleList()
        self.fuse=nn.ModuleList()
        for i,views in enumerate(g.paths()):
            self.register_buffer(f'paths{i}',views,persistent=False)
            self.layers.append(nn.ModuleList(Attention(d,heads) for _ in views))
            self.fuse.append(Semantic(d))

    def forward(self,x):
        out=[]
        for i,h in enumerate(x.split(self.sizes)):
            views=getattr(self,f'paths{i}')
            paths=torch.stack([F.elu(layer(h,adj)) for layer,adj in zip(self.layers[i],views)])
            out.append(self.fuse[i](paths))
        return torch.cat(out)


class MessagePassing(nn.Module):
    def __init__(self,name,g,depth,d=128):
        super().__init__()
        self.name=name
        if name=='R-GCN':
            adj,layer=g.typed,lambda: Relation(len(g.typed),d)
        elif name=='GraphSAGE':
            adj,layer=g.mean,lambda: nn.Linear(2*d,d)
        elif name=='GCN':
            adj,layer=g.gcn,lambda: nn.Linear(d,d)
        elif name=='GAT':
            adj,layer=g.adj.bool().fill_diagonal_(True),lambda: Attention(d,4)
        else:
            raise ValueError(name)
        self.register_buffer('adj',adj,persistent=False)
        self.layers=nn.ModuleList(layer() for _ in range(depth))

    def forward(self,x):
        for i,layer in enumerate(self.layers):
            if i:
                x=F.dropout(x,.3,self.training)
            if self.name=='GraphSAGE':
                x=F.normalize(F.relu(layer(torch.cat((x,self.adj@x),1))),p=2,dim=1)
            elif self.name=='GCN':
                x=F.relu(layer(self.adj@x))
            elif self.name=='GAT':
                x=F.elu(layer(x,self.adj))
            else:
                x=F.relu(layer(x,self.adj))
        return x


class APPNP(nn.Module):
    def __init__(self,g,alpha):
        super().__init__()
        self.project=nn.Linear(128,128)
        self.register_buffer('operator',g.appnp(10,alpha),persistent=False)

    def forward(self,x):
        return self.operator@self.project(x)


class TFHNN(nn.Module):
    """Diffuse fixed block-aligned input features once before any learned layer."""
    def __init__(self,g,features,external):
        super().__init__()
        key=('tf',external)
        if key not in g.cache:
            raw=torch.block_diag(*(x.cpu() for x in features))
            g.cache[key]=tf_diffusion(g,3,.2,external)@raw
        self.register_buffer('propagated',g.cache[key],persistent=False)
        self.project=nn.Sequential(nn.Linear(self.propagated.size(1),128),nn.BatchNorm1d(128),
                                   nn.ReLU(),nn.Dropout(.3))

    def forward(self,features):
        return self.project(self.propagated)


class Coefficients(nn.Module):
    """Final attention row for one of the two temporal series."""
    def __init__(self,d,heads=4):
        super().__init__()
        self.dim=d//heads
        self.q=nn.Linear(d,d)
        self.k=nn.Linear(d,d)

    def forward(self,states):
        pool=states.mean(1)
        q=self.q(pool[-1]).view(-1,self.dim)
        k=self.k(pool).view(len(pool),-1,self.dim)
        c=((k*q).sum(-1).mean(1)/math.sqrt(self.dim)).tanh()
        # Bounded variant from the PharmHGR supplement.
        return c/c.abs().sum().clamp_min(1.)


class GRAMA(nn.Module):
    """One graph-adaptive ARMA block. p=q=R=L and GCN innovations."""
    def __init__(self,g,length,d=128):
        super().__init__()
        self.register_buffer('adj',g.gcn,persistent=False)
        self.init=nn.ModuleList(nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,d)) for _ in range(length))
        self.ar=Coefficients(d)
        self.ma=Coefficients(d)
        self.graph=nn.ModuleList(nn.Linear(d,d,bias=False) for _ in range(length))

    def forward(self,x):
        f=torch.stack([layer(x) for layer in self.init])
        delta=torch.cat([f[1:]-f[:-1],torch.zeros_like(f[:1])])
        ar=self.ar(f)[:,None,None]
        ma=self.ma(delta)[:,None,None]
        for graph in self.graph:
            innovation=graph(self.adj@f[-1])
            y=(ar*f+ma*delta).sum(0)+innovation
            f=torch.cat([f[1:],y[None]])
            delta=torch.cat([delta[1:],innovation[None]])
        return F.relu(f[-1])


class GrokFormer(nn.Module):
    """Node variant with one linear-attention head and Fourier spectral branch."""
    def __init__(self,g,k,d=128):
        super().__init__()
        e,u=g.spectrum()
        self.register_buffer('u',u,persistent=False)
        powers=e[:,None]**torch.arange(1,k+1)
        phase=powers[:,:,None]*torch.arange(1,9)
        self.register_buffer('basis',torch.cat([torch.ones_like(phase[:,:,:1]),phase.sin(),phase.cos()],-1),
                             persistent=False)
        self.fourier=nn.ModuleList(nn.Linear(17,1) for _ in range(k))
        self.mix=nn.Linear(k,1,bias=False)
        self.embed=nn.Sequential(nn.Dropout(.3),nn.Linear(d,d),nn.ReLU(),nn.Linear(d,d),nn.Dropout(.3))
        self.norm1=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.proj=nn.Linear(d,d)
        self.dropout=nn.Dropout(.3)
        self.spectral_dropout=nn.Dropout(.7)
        self.ffn=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))

    def response(self):
        bands=[m(self.basis[:,i,:]) for i,m in enumerate(self.fourier)]
        return self.mix(torch.cat(bands,dim=1)).squeeze(-1)

    def filter(self,x):
        return self.u@(self.response()[:,None]*(self.u.T@x))

    def forward(self,x):
        h=self.embed(x)
        q,k,v=self.qkv(self.norm1(h)).chunk(3,dim=1)
        attention=self.proj(q@self.dropout(k.T@v))
        z=h+self.dropout(attention)+self.spectral_dropout(self.filter(h))
        return z+self.dropout(self.ffn(z))
