"""Standard single-head adaptations used in the manuscript comparisons."""
import torch
from torch import nn
from torch.nn import functional as F

from .backbones import APPNP, GRAMA, HAN, TFHNN, Graph, GrokFormer, MessagePassing
from .data import DIMS, LOCK
from .decoder import Decoder
from .encoders import BioEncoder


class Baseline(nn.Module):
    """Keep the archived module names and initialization order for seed replay."""

    def __init__(self, task, encoder, precomputed=False):
        super().__init__()
        self.task = task
        self.bio = None if precomputed else BioEncoder(768, 1024, 768, 128)
        self.decoder = Decoder(384)
        self.encoder = encoder

    @property
    def ranker(self):
        return self.decoder

    def forward(self, data):
        features = data["features"]
        if self.bio is None:
            return self.encoder(features)
        return self.encoder(torch.cat(self.bio(*features)))

    def objective(self, data):
        rows, _ = data["pairs"][0]
        logits = self.decoder(self(data), *rows[:, :3].T)
        bce = F.binary_cross_entropy_with_logits(logits, rows[:, 3].float())
        return .30 * bce, {"bce": bce}


def baseline(task, name, data, variant):
    if name not in LOCK["baselines"] or variant not in (0, 1):
        raise ValueError((name, variant))
    features = data["features"]
    # The cache belongs to a single split and contains no fitted parameters.
    if "graph" not in data:
        data["graph"] = Graph(data["binary"], data["pairs"][0][1], DIMS)
    graph = data["graph"]
    if name == "MLP":
        encoder = nn.Identity() if not variant else nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(.3))
    elif name == "HAN":
        encoder = HAN(graph, (2, 4)[variant])
    elif name == "APPNP":
        encoder = APPNP(graph, (.1, .2)[variant])
    elif name == "TF-HNN":
        encoder = TFHNN(graph, features, bool(variant))
    elif name == "GRAMA-GCN":
        encoder = GRAMA(graph, (2, 4)[variant])
    elif name == "GrokFormer":
        encoder = GrokFormer(graph, (2, 5)[variant])
    else:
        encoder = MessagePassing(name, graph, variant + 1)
    return Baseline(task, encoder, precomputed=name == "TF-HNN").to(features[0].device)
