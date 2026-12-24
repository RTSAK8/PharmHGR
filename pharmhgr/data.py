"""Rebuild the frozen V12 inputs without shipping the source records."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, train_test_split


LOCK = json.loads(Path(__file__).with_name("v12.json").read_text())
DIMS = (232, 657, 151)
TARGET = {"gene": 1, "disease": 2}
IDS = ["Drug_ID", "Gene_ID", "Disease_ID"]
RELATIONS = (
    ("ppi", "Gene_ID_1", "Gene_ID_2"),
    ("drug_protein", "Drug_ID", "Gene_ID"),
    ("drug_drug", "Drug_ID_1", "Drug_ID_2"),
    ("protein_disease", "Gene_ID", "Disease_ID"),
)


ARM_GROUPS = {
    "all": LOCK["arms"],  # Preserve the seven original PharmHGR arms.
    "baselines": LOCK["baselines"],
    "paper": LOCK["arms"] + LOCK["baselines"],
}


def recipe(task, fold, arm):
    """Retrieve the fixed training settings and split checksum for a manuscript run."""
    key = f"{task}_f{fold}"
    settings = LOCK["recipes"][key]
    if arm in LOCK["arms"]:
        return settings
    params = LOCK["baseline_recipes"][key][arm]
    return dict(params, split=settings["split"])


def seed(*values):
    return int(np.random.SeedSequence(values).generate_state(1)[0])


class Inputs:
    def __init__(self, directory):
        directory = Path(directory)
        for file, expected in LOCK["files"].items():
            if hashlib.sha256((directory / file).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Input checksum mismatch for {file}")

        def read(name):
            return pd.read_csv(directory / f"{name}.csv")

        vocab = {}
        features = []
        for i, col in enumerate(IDS):
            frame = read(col[:-3].lower() + "_embeddings").drop_duplicates(col).set_index(col)
            vocab[col] = {key: k + sum(DIMS[:i]) for k, key in enumerate(frame.index)}
            features.append(torch.from_numpy(np.ascontiguousarray(frame.to_numpy(), dtype=np.float32)))
        self.features = tuple(features)

        edges, types = [], []
        for relation, (name, a, b) in enumerate(RELATIONS):
            df = read(name)
            pair = pd.DataFrame({
                c: df[c].map(vocab[c.removesuffix("_1").removesuffix("_2")]) for c in (a, b)
            })
            edge = pair.dropna().to_numpy(dtype=np.int64).T
            edges.extend((edge, edge[::-1]))
            types.append(np.full(edge.shape[1] * 2, relation, dtype=np.int64))
        self.binary = torch.from_numpy(np.hstack(edges)), torch.from_numpy(np.concatenate(types))

        def mapped(name):
            df = read(name)
            ids = pd.DataFrame({col: df[col].map(vocab[col]) for col in IDS})
            return ids.dropna().drop_duplicates().assign(label=1).to_numpy(dtype=np.int64)

        self.source = mapped("triplets")
        seen = set(map(tuple, self.source[:, :3]))
        external = mapped("drugbank_triplets")
        self.target = external[[tuple(x) not in seen for x in external[:, :3]]]


def sample(parts, column, rng):
    """Three attempts per positive, no retries. Block only current and earlier records."""
    pool = np.unique(parts[0][:, column]).tolist()
    blocked = set()
    for pos in parts:
        blocked.update(map(tuple, pos[:, :3]))
        negatives = []
        for triple in pos[:, :3]:
            candidates = [x for x in pool if x != triple[column]]
            for _ in range(3):
                row = list(triple)
                row[column] = rng.choice(candidates)
                key = tuple(row)
                if key not in blocked:
                    blocked.add(key)
                    negatives.append((*key, 0))
        rows = np.vstack((pos, np.asarray(negatives, dtype=np.int64).reshape(-1, 4)))
        rng.shuffle(rows)
        # The reference loaded each table from CSV into a column-major pandas block.
        yield np.asfortranarray(rows), np.asfortranarray(pos[:, :3])


def split(inputs, task, fold):
    cfg = LOCK["recipes"][f"{task}_f{fold}"]
    source = inputs.source
    if fold:
        outer, test = list(KFold(5, shuffle=True, random_state=42).split(source))[fold - 1]
        train, val = train_test_split(outer, test_size=.15, random_state=seed(42, fold, 1))
        parts = [source[i] for i in (train, val, test)]
    else:
        train, val = train_test_split(source, test_size=.15, random_state=seed(42, 0, 1))
        parts = [train, val, inputs.target]
    column = TARGET[task]
    pairs = list(sample(parts, column, np.random.RandomState(seed(42, fold, 2, column))))
    records = parts + [rows for rows, _ in pairs]
    actual = hashlib.sha256(b"".join(x.tobytes() for x in records)).hexdigest()
    if actual != cfg["split"]:
        raise ValueError(f"Split mismatch for {task} fold {fold}: {actual}")
    return pairs


def tensors(inputs, pairs, device):
    features = tuple(x.to(device) for x in inputs.features)
    binary = tuple(x.to(device) for x in inputs.binary)
    pairs = [(torch.as_tensor(rows, device=device), torch.as_tensor(pos, device=device))
             for rows, pos in pairs]
    train = pairs[0][1]
    edge = torch.arange(len(train), device=device).repeat_interleave(3)
    hp = torch.stack((train.reshape(-1), edge))
    return dict(features=features, binary=binary, hp=hp, pairs=pairs)
