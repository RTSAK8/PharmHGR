# Reproduction protocol

## Inputs

Request the study inputs from the corresponding author under the source providers' terms. Place all nine files together in a private directory outside the checkout. The original headers, row order and file bytes matter. The loader verifies all nine SHA-256 values and each reconstructed split against [the frozen configuration](../pharmhgr/v12.json). The protocol digest identifies the archived experiment manifest. It is separate from the Git commit identifier.

| File | Expected columns |
| --- | --- |
| `drug_embeddings.csv` | Drug_ID, 768 features |
| `gene_embeddings.csv` | Gene_ID, 1,024 features |
| `disease_embeddings.csv` | Disease_ID, 768 features |
| `ppi.csv` | Gene_ID_1, Gene_ID_2 |
| `drug_protein.csv` | Drug_ID, Gene_ID |
| `drug_drug.csv` | Drug_ID_1, Drug_ID_2 |
| `protein_disease.csv` | Gene_ID, Disease_ID |
| `triplets.csv`, `drugbank_triplets.csv` | Drug_ID, Gene_ID, Disease_ID |

The feature matrices define the candidate vocabulary of 232 drugs, 657 genes and 151 diseases. The 1,184 unique mapped PharmGKB positives contain 232 drugs, 573 genes and 140 diseases. The remaining 84 genes and 11 diseases have features and can participate in the supplied binary graph, listwise sampling and full-vocabulary ranking. They have no positive PharmGKB triplet and cannot enter the classification replacement pool through training positives. See [Table 1 data](../reference/dataset_distribution.csv).

## Settings and sampling

- **Five-fold CV.** The 1,192 mapped PharmGKB records yield 1,184 distinct triples. Random triple splits use shuffled five-fold cross-validation with seed 42. Each split reserves 15% of the outer training partition for validation. Fold IDs run from 1 through 5.
- **Cross-dataset transfer.** Of 150 DrugBank records, 73 map to the vocabulary. Excluding 22 shared positives leaves 51 test triples. Fold 0 uses 1,006 PharmGKB training and 178 validation positives. The external test set is fixed across seeds.
- **Classification negatives.** For each positive, make three replacement attempts using target IDs observed among training positives, excluding the current target. Reject collisions without retrying. Each stage blocks the current positives, accepted negatives and all earlier records. Later positives are unknown when sampling earlier negatives. The [split manifest](../reference/samples.csv) gives exact counts.
- **Graph inputs.** Only training positives form supervised hyperedges. The four external relations are loaded in both directions from their full supplied files. No split-specific filter removes external edges. All methods use identical classification records, validation criteria and ranking populations.

## Model and losses

1. Project the type-specific features to 128 dimensions. Pass the representations through a triplet hypergraph and an R-GCN. Layer-normalize each branch and compute a scalar gate per entity from the two representations and a type-specific bias. Concatenate the scaled branches and project back to 128 dimensions.
2. Fit a logistic regression on the training classification rows. The four features are the drug–gene and gene–disease edge indicators, followed by the log-one-plus drug and disease degrees of the gene. Subtract the training class log odds and freeze the result. Add this Relation Score to both decoder logits. Only the gene–disease indicator can vary across candidate diseases for a fixed drug and gene.
3. Initialize two independent triplet decoders with the same parameters. The classification head learns from binary cross-entropy (BCE). The ranking head learns from false-negative-aware listwise ranking (FALR). The two heads share the encoder and maintain separate batch-normalization statistics.
4. Query-conditioned contrastive learning (QCCL) averages gene, drug and disease directions at temperature 0.3. Each paired row is the sole positive in its in-batch softmax. Drug prediction is auxiliary.
5. FALR draws 64 competitors per training positive with replacement from the full target vocabulary. Matches to the current target are redrawn up to three times. Repeated competitors remain. Self-adversarial weights are detached. The model attenuates known training answers, then floors the combined weights at 1e-8 without renormalization. The archived implementation calls this loss `integrate_qfal`.

The objective is `b × BCE + q × QCCL + w × FALR`. The fixed recipes use `b = 0.30`. In [v12.json](../pharmhgr/v12.json), `temp`, `rho` and `adv` set the listwise temperature, known-positive attenuation and adversarial temperature. `lr` and `drop` set the Adam learning rate and R-GCN dropout. Training uses these frozen settings without launching a hyperparameter search.

## Ablations

| `--arm` | Change from `full` |
| --- | --- |
| `full` | Gated dual decoder with Relation Score, QCCL and FALR |
| `no_hg` | Zero the hypergraph branch before fusion |
| `no_rgcn` | Zero the R-GCN branch while keeping the fixed Relation Score |
| `no_score` | Remove the Relation Score from both heads |
| `no_qccl` | Remove the QCCL gradient, preserving its forward random draws |
| `no_falr` | Remove the listwise loss and ranking decoder, then rank with classification logits |
| `fixed_gate` | Fix gate weights at 0.5 while keeping normalization and projection |

The hypergraph and R-GCN ablations retain the forward random draws of the masked branch. The `no_falr` comparison also changes the scoring head used for ranking. It measures the joint effect of the listwise objective and the dedicated ranking head. The `R-GCN` baseline is a separate single-head model. See [baseline adaptations](baselines.md).

## Selection and evaluation

Adam uses weight decay 0.0001 for up to 1,000 full-batch steps. Validate at step 1 and every 10 steps. Stop after eight checks without improved validation MRR. Keep the earliest checkpoint with the highest validation MRR. Choose the threshold maximizing validation F1 at that checkpoint and apply it unchanged to the held-out classification rows.

- **Classification** reports AUROC, trapezoidal area under the precision–recall curve, F1 and thresholded recall on the sampled rows.
- **Ranking** uses descending logits across 657 genes or 151 diseases for every held-out positive. All other known answers remain in the candidate pool. MRR averages reciprocal ranks. Hit@K and Recall@K both denote the fraction of positives ranked at or above the cutoff. A query with multiple held-out positives contributes once per positive.
- **Aggregation** first averages the five CV folds equally for each seed. Both settings report means and sample standard deviations across five seeds. The query and frequency analyses pool held-out positives across folds within a seed before stratification.

| Task | Evaluation seeds |
| --- | --- |
| Gene | 3001, 3109, 3203, 3307, 3413 |
| Disease | 2101, 2203, 2309, 2411, 2521 |

The initialization and each step use a NumPy SeedSequence over the base seed, fold, target column and step. The reference used deterministic PyTorch algorithms in warning mode for Gene and disabled that mode for Disease.

## Environment

The reference GPU runs used Python 3.10.12, PyTorch 2.7.1 with CUDA 12.8, NumPy 1.26.3, pandas 2.3.0 and scikit-learn 1.7.0 on an RTX A6000. The archive did not record the PyTorch Geometric version. The package pins PyTorch Geometric 2.6.1, which was used for CPU equivalence testing.

Local CPU checks used Python 3.12, PyTorch 2.6.0, PyTorch Geometric 2.6.1, NumPy 2.0.2, pandas 2.2.3 and scikit-learn 1.6.1. All 17 configurations were checked against the archived implementation at initialization and after one Adam step on fold 1 and transfer for both targets, using the first evaluation seed for each target. Hardware, kernel and dependency versions can affect later steps and checkpoint selection.

## Interpretation

This evaluation allows shared entities and queries across splits. Across the five folds, 14 Gene and 4 Disease training negatives coincide with test positives. Transfer has 2 Gene and 0 Disease such collisions. The supplied fixed features and relations lack a verified temporal cutoff. Results measure recovery under this retrospective protocol.

The 51 external targets involve 18 distinct genes and 18 distinct diseases. Every target occurs in the corresponding source training partition. Model development included earlier inspection of external results, and tuning budgets varied by method. Seed variation describes optimization on the same external sample. It does not quantify uncertainty across independent external datasets.
