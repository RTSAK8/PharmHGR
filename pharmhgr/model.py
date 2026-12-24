"""V12 gated dual decoder. The Relation Score is fixed after fitting the training set."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F

from .data import DIMS, LOCK, TARGET
from .decoder import Decoder
from .encoders import BioEncoder, HgnnEncoder, RelationalGraphEncoder
from .losses import integrate_qccl, integrate_qfal
from .query_conditioning import MultiLayerFiLMConditionalEntityEncoder, QueryEncoder


def relation_score(binary, train):
    """Return a factorized score over the full vocabulary, learned on training labels only."""
    edges, types = (v.detach().cpu().numpy() for v in binary)
    d, g, c = DIMS
    x, y = edges
    a, b = np.zeros((d, g)), np.zeros((g, c))
    mask = (types == 1) & (x < d)
    a[x[mask], y[mask] - d] = 1
    mask = (types == 3) & (x < d + g)
    b[x[mask] - d, y[mask] - d - g] = 1
    la, lb = np.log1p(a.sum(0)), np.log1p(b.sum(1))
    i, j, k, label = train.detach().cpu().numpy().T
    j, k = j - d, k - d - g
    design = np.column_stack([a[i, j], b[j, k], la[j], lb[j]])
    fit = LogisticRegression(C=1., solver="lbfgs", max_iter=500, tol=1e-10, random_state=0)
    fit.fit(design, label)
    if fit.n_iter_[0] >= 500:
        raise RuntimeError("Relation Score fit did not converge")
    w = fit.coef_[0]
    intercept = float(fit.intercept_[0] - np.log(label.mean() / (1 - label.mean())))
    tables = (intercept + w[0] * a + w[2] * la, w[1] * b + w[3] * lb[:, None])
    return tuple(torch.as_tensor(t, dtype=torch.float32, device=train.device) for t in tables)


class Gate(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.projection = projection
        self.gate = nn.Linear(projection.in_features, 1, bias=False)
        nn.init.zeros_(self.gate.weight)
        self.bias = nn.Parameter(torch.zeros(3))
        types = torch.repeat_interleave(torch.arange(3), torch.tensor(DIMS))
        self.register_buffer("types", types, persistent=False)

    def forward(self, x):
        h, r = (F.layer_norm(v, (v.shape[-1],)) for v in x.chunk(2, dim=1))
        alpha = (self.gate(torch.cat((h, r), dim=1)) + self.bias[self.types, None]).sigmoid()
        return self.projection(torch.cat((2 * alpha * h, 2 * (1 - alpha) * r), dim=1))


class WithRelationScore(nn.Module):
    def __init__(self, decoder, tables):
        super().__init__()
        self.net = decoder
        self.register_buffer("table", tables[0])
        self.register_buffer("disease", tables[1])

    def forward(self, z, x, y, c):
        score = self.net(z, x, y, c)
        gene = y - DIMS[0]
        return score + self.table[x, gene] + self.disease[gene, c - sum(DIMS[:2])]


def backbone(drop):
    """Preserve the archived parameter names, creation order and second initialization."""
    net = nn.Module()
    net.bio_encoder = BioEncoder(768, 1024, 768, 128)
    net.graph_encoder = HgnnEncoder(in_channels=128, dim_1=512, use_residual=True,
                                    jk="last", norm="batch", hyperedge_dropout=0., dropout=.4)
    net.binary_graph_encoder = RelationalGraphEncoder(
        in_channels=128, dim_1=512, num_relations=4, use_residual=True, dropout=drop)
    net.decoder = Decoder(384)
    net._fusion_gate = nn.Parameter(torch.tensor(0.))  # Inactive legacy checkpoint key.
    net.concat_fuse_proj = nn.Linear(256, 128)
    net.query_encoder = QueryEncoder(128, 64, dropout=.3)
    net.conditional_entity_encoder = MultiLayerFiLMConditionalEntityEncoder(128, 64, 2, ln=False)
    for layer in (net.bio_encoder, net.graph_encoder, net.binary_graph_encoder, net.decoder):
        layer.reset_parameters()
    nn.init.xavier_uniform_(net.concat_fuse_proj.weight)
    nn.init.zeros_(net.concat_fuse_proj.bias)
    net.query_encoder.reset_parameters()
    net.conditional_entity_encoder.reset_parameters()
    return net


class PharmHGR(nn.Module):
    def __init__(self, task, arm, data, cfg):
        super().__init__()
        if arm not in LOCK["arms"] or task not in TARGET:
            raise ValueError((task, arm))
        self.task, self.arm, self.cfg = task, arm, cfg
        device = data["features"][0].device
        self.net = net = backbone(cfg["drop"]).to(device)
        net.concat_fuse_proj = Gate(net.concat_fuse_proj).to(device)
        if arm == "fixed_gate":
            net.concat_fuse_proj.gate.requires_grad_(False)
            net.concat_fuse_proj.bias.requires_grad_(False)
        if arm != "no_falr":
            net.rank_decoder = deepcopy(net.decoder)
        if arm != "no_score":
            tables = relation_score(data["binary"], data["pairs"][0][0])
            net.decoder = WithRelationScore(net.decoder, tables)
            if arm != "no_falr":
                net.rank_decoder = WithRelationScore(net.rank_decoder, tables)

    @property
    def decoder(self):
        return self.net.decoder

    @property
    def ranker(self):
        return getattr(self.net, "rank_decoder", self.net.decoder)

    def forward(self, data):
        net = self.net
        x = torch.cat(net.bio_encoder(*data["features"]))
        h = net.graph_encoder(x, data["hp"])
        r = net.binary_graph_encoder(x, *data["binary"])
        # Preserve dropout consumption even in a disabled branch.
        if self.arm == "no_hg":
            h = torch.zeros_like(h)
        if self.arm == "no_rgcn":
            r = torch.zeros_like(r)
        return net.concat_fuse_proj(torch.cat([h, r], dim=1))

    def objective(self, data):
        net, cfg = self.net, self.cfg
        rows, pos = data["pairs"][0]
        z = self(data)
        logits = net.decoder(z, *rows[:, :3].T)
        d, g, c = pos.T

        def qccl(head, tail, answer, kind):
            return integrate_qccl(net, head, tail, answer, entity_embeddings=z, temperature=.3,
                                  query_type=kind, norm_mode="symmetric", multi_positive_mode="strict")

        # Keep the same RNG stream for the downstream FALR draws in no_qccl.
        q = (qccl(d, c, g, "gene") + qccl(g, c, d, "drug") + qccl(d, g, c, "disease")) / 3
        bce = F.binary_cross_entropy_with_logits(logits, rows[:, 3].float())
        losses = dict(bce=bce, qccl=q)
        total = cfg["b"] * bce
        if self.arm != "no_qccl":
            total = total + cfg["q"] * q
        if self.arm != "no_falr":
            rank = integrate_qfal(
                SimpleNamespace(decoder=self.ranker), z, d, g, c, *DIMS, [self.task],
                num_negatives=64, temperature=cfg["temp"], false_negative_weight=cfg["rho"],
                adversarial_temperature=cfg["adv"])
            losses["falr"] = rank
            total = total + cfg["w"] * rank
        return total, losses
