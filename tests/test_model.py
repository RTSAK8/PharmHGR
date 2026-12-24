import pytest
import torch

from pharmhgr.data import LOCK
from pharmhgr.model import PharmHGR


def tiny_data():
    """Synthetic features retain all candidate IDs and contain no real records."""
    torch.manual_seed(24)
    features = tuple(torch.randn(n, d) for n, d in [(232, 768), (657, 1024), (151, 768)])
    edges = torch.tensor([[232, 0, 0, 232], [233, 232, 1, 889]])
    binary = torch.cat([edges, edges.flip(0)], 1), torch.arange(4).repeat(2)
    rows = torch.tensor([[0, 232, 889, 1], [1, 233, 890, 1], [2, 234, 891, 1],
                         [0, 235, 889, 0], [1, 236, 890, 0], [2, 237, 891, 0]])
    pos = rows[:3, :3]
    hp = torch.stack((pos.reshape(-1), torch.arange(3).repeat_interleave(3)))
    return dict(features=features, binary=binary, hp=hp, pairs=[(rows, pos)])


@pytest.mark.parametrize("arm", ["full", "no_hg", "no_rgcn", "no_score",
                                 "no_qccl", "no_falr", "fixed_gate"])
def test_training_paths(arm):
    data = tiny_data()
    model = PharmHGR("gene", arm, data, LOCK["recipes"]["gene_f1"])
    loss, parts = model.objective(data)
    assert torch.isfinite(loss)
    loss.backward()

    def active(layer):
        return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in layer.parameters())

    net = model.net
    assert active(net.graph_encoder) == (arm != "no_hg")
    assert active(net.binary_graph_encoder) == (arm != "no_rgcn")
    assert active(net.concat_fuse_proj.gate) == (arm != "fixed_gate")
    assert active(net.concat_fuse_proj.projection)
    assert active(net.query_encoder) == (arm != "no_qccl")
    assert active(net.decoder)
    assert hasattr(net.decoder, "table") == (arm != "no_score")
    assert (model.ranker is net.decoder) == (arm == "no_falr")
    assert ("falr" in parts) == (arm != "no_falr")
    if arm != "no_falr":
        assert active(net.rank_decoder)
        assert not set(net.rank_decoder.parameters()) & set(net.decoder.parameters())
