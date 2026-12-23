"""Offline teacher-agreement diagnostics: held-out teacher games vs a matched sample of training games.

usage: offline_diag.py CHECKPOINT OUT_DIR [--eps E] [--train-games 100]
"""
import argparse
import json
import random
from pathlib import Path

import torch

from pylatro import load_game_data
from pylatro_agent.transfer import load_policy
from pylatro_agent.transfer_diagnostics import offline_predictions
from pylatro_agent.vocab import build_vocab
from train_arm import load_games

HERE = Path(__file__).parent
KEYS = ("overall", "family/play_subset", "family/discard_subset", "family/shop_buy", "family/shop_sell_joker",
        "family/shop_leave", "family/shop_reroll", "family/pack_claim", "family/blind_skip")


def subset_dir(games_dir, n, out):
    seeds = json.loads((games_dir / "train_seeds.json").read_text())["seeds"]
    seeds = [s for s in seeds if any((games_dir / f"game_{s}{ext}").exists() for ext in (".pkl", ".parquet"))]
    pick = sorted(random.Random(0).sample(seeds, min(n, len(seeds))))
    out.mkdir(parents=True, exist_ok=True)
    for s in pick:
        src = next(p for p in (games_dir / f"game_{s}.pkl", games_dir / f"game_{s}.parquet") if p.exists())
        link = out / src.name
        if not link.exists():
            link.symlink_to(src.resolve())
    (out / "train_seeds.json").write_text(json.dumps({"seeds": pick}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--eps", type=float, default=None)
    ap.add_argument("--train-games", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--games-dir", type=Path, default=HERE / "games")
    ap.add_argument("--heldout-dir", type=Path, default=HERE / "heldout")
    a = ap.parse_args()
    device = torch.device(a.device)
    vocab = build_vocab(load_game_data())
    model, _, _ = load_policy(a.checkpoint, vocab, device, mixture=a.eps)
    sets = {
        "heldout": a.heldout_dir,
        "train": subset_dir(a.games_dir, a.train_games, a.out / "train_sample"),
    }
    result = {}
    for name, games_dir in sets.items():
        out = a.out / name
        out.mkdir(parents=True, exist_ok=False)
        records = load_games(games_dir)
        steps = {}
        for r in records:
            r.setdefault("step", steps.setdefault(r["seed"], 0))
            steps[r["seed"]] += 1
        report = offline_predictions(model, records, device, out)
        result[name] = {
            k: {"n": report["strata"][k]["decisions"], **report["strata"][k]["decision_weighted"]}
            for k in KEYS if k in report["strata"]
        }
    (a.out / "compare.json").write_text(json.dumps(result, indent=1))
    for k in KEYS:
        row = [k]
        for name in sets:
            m = result[name].get(k)
            row.append("-" if m is None else
                       f"{name}: acc={m['accuracy']:.3f} p={m['teacher_probability']:.3f} "
                       f"cov={'-' if m['candidate_covered'] is None else f'{m['candidate_covered']:.2f}'} n={m['n']}")
        print(" | ".join(row))


if __name__ == "__main__":
    main()
