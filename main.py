"""Train, evaluate or check the V12 manuscript protocol."""
import argparse
from itertools import groupby
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from pharmhgr.data import ARM_GROUPS, Inputs, LOCK, TARGET, split, tensors
from pharmhgr.report import summarize
from pharmhgr.run import fit, schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "train", "evaluate", "summarize"))
    parser.add_argument("--data", type=Path, help="Directory with the nine original CSVs")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--task", choices=(*TARGET, "all"))
    parser.add_argument("--fold", choices=("0", "1", "2", "3", "4", "5", "cv", "all"),
                        help="0 for transfer, 1–5 for one fold, cv for all five, all for both settings")
    parser.add_argument("--arm", choices=(*ARM_GROUPS["paper"], *ARM_GROUPS), default="full",
                        help="all = full and ablations, baselines = ten comparators, paper = all 17")
    parser.add_argument("--seed", type=int, help="Use one V12 seed. Defaults to all five per task")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.action == "summarize":
        summarize(args.out)
        return
    if args.data is None:
        parser.error("--data is required")
    if args.action != "verify" and (not args.task or not args.fold):
        parser.error("choose both --task and --fold")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    try:
        jobs = list(schedule(args.task or "all", args.fold or "all", args.seed, args.arm))
    except ValueError as exc:
        parser.error(str(exc))
    inputs = Inputs(args.data)
    for (task, fold), group in groupby(jobs, key=lambda job: job[:2]):
        pairs = split(inputs, task, fold)
        if args.action == "verify":
            counts = [(len(pos), len(rows) - len(pos)) for rows, pos in pairs]
            print(task, fold, "split verified, (positive, negative) train/val/test", counts)
            continue
        data = tensors(inputs, pairs, args.device)
        for _, _, base, arm in group:
            name = f"{task}_f{fold}_s{base}_{arm}"
            folder = args.out / arm / name
            print(name, args.action, flush=True)
            result = fit(folder, task, fold, base, arm, data, evaluate_only=args.action == "evaluate")
            print(name, "selected step", result["step"], json.dumps(result["test"]), flush=True)


if __name__ == "__main__":
    main()
