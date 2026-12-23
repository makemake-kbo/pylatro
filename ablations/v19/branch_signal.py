"""Are shop_branches.py labels signal or noise? Score both children with the critic ensemble and see
whether the predicted P(win) difference anticipates the realised outcome difference.

usage: branch_signal.py CHECKPOINT ENSEMBLE BRANCH_DIR [--device mps]
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))


def auc(score, label):
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("ensemble", type=Path)
    ap.add_argument("branches", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    a = ap.parse_args()
    from critic_ensemble import load_ensemble
    from pylatro_agent.training.ppo_observations import _obs_dicts_to_batch

    device = torch.device(a.device)
    ens = load_ensemble(a.checkpoint, a.ensemble, device)
    by_seed = collections.defaultdict(list)
    for line in (a.branches / "branches.jsonl").open():
        b = json.loads(line)
        by_seed[b["seed"]].append(b)
    rows, flat = [], []
    for seed, bs in by_seed.items():
        obs = pickle.load(open(a.branches / "obs" / f"{seed}.pkl", "rb"))
        assert len(obs) == len(bs), seed
        for b, (ot, oa) in zip(bs, obs):
            if ot is None or oa is None:
                continue
            rows.append(b)
            flat.extend((ot, oa))
    for o in flat:
        o["scalars"] = o["scalars"].copy()
        o["scalars"][2] = min(max(o["scalars"][2], 1), 8)
    mean, std = [], []
    for i in range(0, len(flat), 256):
        pw = ens(_obs_dicts_to_batch(flat[i:i + 256], device))[:, :, -1].float()
        mean.append(pw.mean(0).cpu().numpy())
        std.append(pw.std(0).cpu().numpy())
    mean, std = np.concatenate(mean).reshape(-1, 2), np.concatenate(std).reshape(-1, 2)
    pred = mean[:, 1] - mean[:, 0]
    conf = pred / np.sqrt(std[:, 0] ** 2 + std[:, 1] ** 2 + 1e-6)
    dwin = np.array([r["alt_won"] - r["won"] for r in rows])
    dante = np.array([r["alt_max_ante"] - r["max_ante"] for r in rows])
    types = np.array([r["alt_type"] for r in rows])
    antes = np.array([r["ante"] for r in rows])
    print(f"{len(rows)} branches scored; win flips {np.sum(dwin != 0)} (alt better {np.sum(dwin > 0)}, worse {np.sum(dwin < 0)})")

    def report(name, sel):
        f = sel & (dwin != 0)
        d = sel & (dante != 0)
        print(f"  {name:22s} n={sel.sum():5d} flips={f.sum():4d}  AUC(pred -> alt wins | flip)={auc(pred[f], dwin[f] > 0):.3f}"
              f"  AUC(pred -> alt reaches further | ante changed)={auc(pred[d], dante[d] > 0):.3f}")
    report("all", np.ones(len(rows), bool))
    for t in sorted(set(types)):
        report(t, types == t)
    for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8)):
        report(f"ante {lo}-{hi}", (antes >= lo) & (antes <= hi))
    print("\nrealised outcome by predicted-delta bucket (does the critic's ranking pay out?):")
    for lo, hi in ((-1, -0.05), (-0.05, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, 0.05), (0.05, 1)):
        s = (pred >= lo) & (pred < hi)
        if s.sum():
            print(f"  pred Δ in [{lo:+.2f},{hi:+.2f}): n={s.sum():5d} mean pred {pred[s].mean():+.3f} "
                  f"realised Δwin {dwin[s].mean():+.3f} ± {dwin[s].std() / np.sqrt(s.sum()):.3f}  Δante {dante[s].mean():+.3f}")
    print("\nconfident calls (|pred|/spread > 2):")
    for sign, name in ((1, "alt predicted better"), (-1, "alt predicted worse")):
        s = sign * conf > 2
        if s.sum():
            print(f"  {name}: n={s.sum():5d} realised Δwin {dwin[s].mean():+.3f} ± {dwin[s].std() / np.sqrt(s.sum()):.3f}")


if __name__ == "__main__":
    main()
