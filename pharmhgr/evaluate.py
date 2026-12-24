"""Binary metrics on sampled rows and unfiltered ranks over all candidate IDs."""
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
import torch

from .data import DIMS, TARGET


METRICS = ("auroc", "auprc", "f1", "recall", "mrr", "hit1", "hit3", "hit5", "hit10")


def classification(y, prob, threshold=None):
    precision, recall, thresholds = precision_recall_curve(y, prob)
    if threshold is None:
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)
        i = int(np.argmax(f1[:-1]))
        threshold, best = float(thresholds[i]), float(f1[i])
    else:
        pred = prob >= threshold
        tp, fp = int(pred[y == 1].sum()), int(pred[y == 0].sum())
        fn = int((~pred[y == 1]).sum())
        best = 2. * tp / (2. * tp + fp + fn + 1e-10)
    return dict(auroc=float(roc_auc_score(y, prob)), auprc=float(auc(recall, precision)),
                f1=best, threshold=threshold, recall=float((prob[y == 1] >= threshold).mean()))


def raw_ranks(model, z, pos):
    column = TARGET[model.task]
    start, count = sum(DIMS[:column]), DIMS[column]
    ids = torch.arange(start, start + count, device=pos.device)
    args = [values[:, None].expand(-1, count) for values in pos.T]
    args[column] = ids[None, :].expand(len(pos), -1)
    scores = model.ranker(z, *(x.reshape(-1) for x in args)).reshape(len(pos), count)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite ranking scores")
    order = torch.argsort(scores, dim=1, descending=True)
    match = (order + start) == pos[:, column, None]
    return (match.long().argmax(dim=1) + 1).cpu().numpy()


@torch.inference_mode()
def evaluate(model, data, block, threshold=None):
    model.eval()
    rows, pos = block
    z = model(data)
    logits = model.decoder(z, *rows[:, :3].T)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite classification scores")
    prob = logits.sigmoid().cpu().numpy()
    ranks = raw_ranks(model, z, pos)
    scores = classification(rows[:, 3].cpu().numpy(), prob, threshold)
    scores["mrr"] = float((1. / ranks).mean())
    scores.update({f"hit{k}": float((ranks <= k).mean()) for k in (1, 3, 5, 10)})
    return scores, prob, ranks
