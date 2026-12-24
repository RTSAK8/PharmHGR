"""V12 full-batch training, model selection, checkpointing and held-out evaluation."""
import hashlib
import json
import random

import numpy as np
import torch

from .baselines import baseline
from .data import ARM_GROUPS, LOCK, TARGET, recipe, seed
from .evaluate import evaluate
from .model import PharmHGR


MAX_STEPS = 1000


def schedule(task, fold, base, arm):
    if base is not None and (task == "all" or base not in LOCK["seeds"][task]):
        raise ValueError("A single seed requires the matching task and a frozen V12 seed")
    folds = {"all": range(6), "cv": range(1, 6)}
    for name in TARGET if task == "all" else (task,):
        for number in folds[fold] if fold in folds else (int(fold),):
            for choice in ARM_GROUPS.get(arm, (arm,)):
                for value in LOCK["seeds"][name] if base is None else (base,):
                    yield name, number, value, choice


def reseed(value, device):
    random.seed(value)
    np.random.seed(value)
    torch.random.default_generator.manual_seed(value)
    if device.type == "cuda":
        torch.cuda.manual_seed(value)


def state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(path, obj):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def build_model(task, arm, data, cfg):
    if arm in LOCK["baselines"]:
        return baseline(task, arm, data, cfg["variant"])
    return PharmHGR(task, arm, data, cfg)


def fit(folder, task, fold, base, arm, data, evaluate_only=False):
    """Resume a matching run or evaluate its best checkpoint. One writer per folder."""
    device = data["features"][0].device
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(task == "gene", warn_only=True)
    cfg = recipe(task, fold, arm)
    ident = dict(task=task, fold=fold, seed=base, arm=arm, params=cfg,
                 protocol=LOCK["protocol_sha256"], limit=MAX_STEPS)
    ck = folder / "checkpoint.pt"
    metrics, pred = folder / "metrics.json", folder / "predictions.npz"
    if metrics.exists():
        complete = json.loads(metrics.read_text())
        if (complete["run"] != ident or not ck.is_file() or
                hashlib.sha256(pred.read_bytes()).hexdigest() != complete["predictions"]):
            raise ValueError(f"Inconsistent existing results in {folder}")
        if not evaluate_only:
            return complete
    elif evaluate_only:
        raise FileNotFoundError(f"No completed run in {folder}")

    def reset(step):
        reseed(seed(base, fold, TARGET[task], step), device)

    reset(0)
    model = build_model(task, arm, data, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=.0001)
    first, best, trace, stale = 1, None, [], 0
    folder.mkdir(parents=True, exist_ok=True)
    if ck.is_file():
        saved = torch.load(ck, map_location="cpu", weights_only=True)
        if saved["run"] != ident:
            raise ValueError(f"Checkpoint does not match {ident}")
        best, trace = saved["best"], saved["trace"]
        if "optimizer" in saved:
            if evaluate_only:
                raise ValueError(f"Incomplete checkpoint in {folder}")
            first, stale = saved["step"] + 1, saved["stale"]
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
        else:
            first = MAX_STEPS + 1

    _, val, test = data["pairs"]
    for step in range(first, MAX_STEPS + 1):
        if stale >= 8:
            break
        reset(step)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, parts = model.objective(data)
        loss.backward()
        optimizer.step()
        if step != 1 and step % 10:
            continue
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        scores, _, _ = evaluate(model, data, val)
        trace.append(dict(step=step, loss=loss.item(), **{k: v.item() for k, v in parts.items()}, **scores))
        if best is None or scores["mrr"] > best["val"]["mrr"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = dict(state=state, val=scores, step=step)
            stale = 0
        else:
            stale += 1
        if step == 1 or step % 100 == 0:
            save_checkpoint(ck, dict(run=ident, trace=trace, best=best, stale=stale, step=step,
                                     model=model.state_dict(), optimizer=optimizer.state_dict()))

    model.load_state_dict(best["state"])
    _, val_prob, val_rank = evaluate(model, data, val)
    scores, prob, rank = evaluate(model, data, test, best["val"]["threshold"])
    state = state_hash(model.state_dict())
    if evaluate_only:
        if state != complete["state"]:
            raise ValueError(f"Checkpoint state hash mismatch in {folder}")
        return dict(complete, test=scores)

    arrays = dict(val_prob=val_prob, val_rank=val_rank, test_prob=prob, test_rank=rank)
    for name, (rows, pos) in (("val", val), ("test", test)):
        arrays[name + "_rows"] = rows.cpu().numpy()
        arrays[name + "_pos"] = pos.cpu().numpy()
    np.savez_compressed(folder / "writing.npz", **arrays)
    (folder / "writing.npz").replace(pred)
    result = dict(run=ident, steps=trace[-1]["step"], step=best["step"], state=state, trace=trace,
                  val=best["val"], test=scores, predictions=hashlib.sha256(pred.read_bytes()).hexdigest())
    save_checkpoint(ck, dict(run=ident, trace=trace, best=best))
    tmp = metrics.with_suffix(".part")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(metrics)
    return result
