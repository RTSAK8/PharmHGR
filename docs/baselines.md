# Standard baselines

These are independent adaptations of the cited model families to drug–gene–disease completion. The implementation is in [backbones.py](../pharmhgr/backbones.py) and [baselines.py](../pharmhgr/baselines.py). No external checkout or pretrained checkpoint is needed.

Every baseline has one triplet decoder for both classification and ranking. Each learns from `0.30 × BCE` only. Relation Score, gated fusion, QCCL, FALR and the second decoder are specific to PharmHGR. All methods use the [same data partitions, sampled rows and evaluation](protocol.md#settings-and-sampling).

For pairwise graph models, each positive training triplet supplies three unordered pairs. The homogeneous adjacency merges duplicates across these pairs and the four external relations. The relational baseline keeps seven separate types. The MLP uses entity features alone. TF-HNN uses the training incidence matrix and optionally the external pairs. The output width is 128 for each entity.

## Model sources

| Model | Cited work and code | Implementation choices for this comparison |
| --- | --- | --- |
| MLP | [Rumelhart, Hinton & Williams, 1986](https://www.nature.com/articles/323533a0) | The citation concerns backpropagation in general. Use the original type-specific projections, optionally one extra hidden layer, and the shared decoder. No graph input. |
| GCN | [Kipf & Welling, 2017](https://arxiv.org/abs/1609.02907), [layers](https://github.com/tkipf/gcn/blob/master/gcn/layers.py) | Symmetric degree normalization after adding self-loops, learned maps and ReLU. |
| GraphSAGE | [Hamilton et al., 2017](https://arxiv.org/abs/1706.02216), [aggregators](https://github.com/williamleif/GraphSAGE/blob/master/graphsage/aggregators.py) | Mean aggregation, concatenate the self and neighbor vectors before a learned projection, then ReLU and row normalization. Use all neighbors for the small graph. |
| GAT | [Veličković et al., 2018](https://arxiv.org/abs/1710.10903), [attention](https://github.com/PetarV-/GAT/blob/master/utils/layers.py) | Four additive attention heads, masked softmax over neighbors including self, attention dropout and ELU. Concatenate the embedding heads. |
| APPNP | [Gasteiger et al., 2019](https://arxiv.org/abs/1810.05997), [propagation](https://github.com/gasteigerjo/ppnp/blob/master/ppnp/pytorch/propagation.py) | Ten personalized propagation steps on the latent prediction. Precompute the linear diffusion operator, with no edge dropout. |
| R-GCN | [Schlichtkrull et al., 2018](https://arxiv.org/abs/1703.06103), [layers](https://github.com/tkipf/relational-gcn/blob/master/rgcn/layers/graph.py) | Relation-wise mean, one full linear map for each of seven undirected relations, separate self transformation. |
| HAN | [Wang et al., 2019](https://arxiv.org/abs/1903.07293), [model](https://github.com/Jhy1993/HAN/blob/master/models/gat.py) | Separate node attention by meta-path and global semantic attention within each entity type. Use direct drug–drug and gene–gene links, plus all two-hop paths returning to the same type via one other type. Add self-links to retain isolated nodes. |
| GRAMA-GCN | [Eliasof et al., 2025](https://proceedings.mlr.press/v267/eliasof25a.html), [equations and appendix](https://arxiv.org/pdf/2501.12732) | One recurrent block. Initialize states with independent MLPs, differences with trailing zero, infer signed AR and MA coefficients from pooled histories by four-head query/key attention, and use GCN innovations. Apply the manuscript's bounded tanh and L1 rule, c / max(1, ‖c‖₁), separately to each series. Use the final state with ReLU. |
| GrokFormer | [Ai et al., 2025](https://proceedings.mlr.press/v267/ai25d.html), [model](https://github.com/GGA23/GrokFormer/blob/main/model.py), [preprocessing](https://github.com/GGA23/GrokFormer/blob/main/preprocess_node_data.py) | Full normalized Laplacian spectrum, weighted Fourier features on powers of eigenvalues, one unscaled linear attention head and residual feed-forward layer. Use one block, eight frequencies per power, embedding outputs, and dropout 0.3 (spectral branch 0.7). |
| TF-HNN | [Tang et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ad9804eed175610302917a0c21ab9b52-Abstract-Conference.html), [equations 5 and 6](https://arxiv.org/pdf/2402.05569) | Block-align raw inputs with zero padding by modality. Use a fixed symmetrically normalized clique expansion with per-hyperedge weight inverse to its size and an identity residual. Apply restart propagation before any learned map, then learn an embedding projection and the triplet decoder. Only propagation is training-free. |

## Validation settings

| Model | Variant 0 | Variant 1 |
| --- | --- | --- |
| MLP | Feature projection | Add a 128-dimensional hidden layer |
| GCN, GraphSAGE, GAT, R-GCN | One layer | Two layers |
| APPNP | Restart 0.1 | Restart 0.2 |
| HAN | Two heads | Four heads |
| GRAMA-GCN | History length 2 | History length 4 |
| GrokFormer | Two spectral powers | Five spectral powers |
| TF-HNN | Training hyperedges | Add external pairs |

Each CV fold uses both variants at learning rates 0.002 and 0.005. GrokFormer uses 0.0005 and 0.002. Transfer adds a fifth configuration with the geometric mean learning rate rounded to eight decimal places and the majority variant from the five CV choices.

The three development seeds are 2657, 2711 and 2833 for Gene and 1637, 1741 and 1871 for Disease. Each candidate score is the weighted sum of mean validation AUROC (0.4), AUPRC (0.4) and MRR (0.2). Ties favor higher AUPRC, AUROC and MRR in that order, then the lower learning rate and earlier variant.

Run `python -m pharmhgr.selection` from the repository root to replay the selection from [1,500 development fits](../reference/baseline_validation.csv). This checks all 120 choices in [v12.json](../pharmhgr/v12.json). The training entry point uses the selected settings with the separate evaluation seeds.
