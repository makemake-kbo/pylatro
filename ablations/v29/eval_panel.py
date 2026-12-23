"""Greedy six-deck panel on 4,800 seeds, 800 per deck, none shared between decks.

usage: eval_panel.py CHECKPOINT NAME [--src SRC_SNAPSHOT] [--per-deck 800] [--offset 0] [--ref NAME]
       eval_panel.py --compare NAME REF

Results go to ablations/v29/eval/NAME/<deck>. Decks already finished are skipped, so a run can be restarted.
--src runs a frozen copy of the repo's src/ and tools/ (its parent folder), for comparing code versions.
Seeds start at 200M; training runs use 4.0M-4.5M (teacher) and 40M-99M (PPO). --offset 800 gives a second,
untouched panel of the same shape for confirming a result chosen on the first.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ablations/v29/eval"
DECKS = ("b_blue", "b_red", "b_black", "b_green", "b_painted", "b_checkered")


def outcomes(name):
    rows = {}
    for deck in DECKS:
        path = OUT / name / deck / "outcomes.jsonl"
        if (path.parent / "summary.json").exists():
            for line in path.open():
                r = json.loads(line)
                rows[deck, r["seed"]] = int(r["won"])
    return rows


def compare(name, ref):
    a, b = outcomes(name), outcomes(ref)
    keys = sorted(set(a) & set(b))
    for deck in (*DECKS, "total"):
        k = [x for x in keys if deck in (x[0], "total")]
        if not k:
            continue
        up, down = sum(a[x] > b[x] for x in k), sum(a[x] < b[x] for x in k)
        n, diff = len(k), (up - down) / len(k)
        se = math.sqrt(max((up + down) / n - diff * diff, 0) / n)
        print(f"{deck:12s} {sum(a[x] for x in k):5d} vs {sum(b[x] for x in k):5d} of {n:5d}  +{up}/-{down}  "
              f"{100 * diff:+.2f} pts (SE {100 * se:.2f})  z {(up - down) / math.sqrt(max(up + down, 1)):+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--src", type=Path, default=ROOT)
    ap.add_argument("--per-deck", type=int, default=800)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", default="14")
    ap.add_argument("--batch", default="64")
    ap.add_argument("--ref")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    env = {**os.environ, "PYTHONPATH": str(a.src / "src")}
    for d, deck in enumerate(DECKS):
        out = OUT / a.name / deck
        if (out / "summary.json").exists():
            continue
        if out.exists():
            out.rename(out.with_name(f"{deck}.partial{len(list(out.parent.glob(deck + '.partial*')))}"))
        out.parent.mkdir(parents=True, exist_ok=True)
        first = 200_000_000 + d * 1_000_000 + a.offset
        seeds = out.parent / f"{deck}.seeds.json"
        seeds.write_text(json.dumps(list(range(first, first + a.per_deck))))
        with (out.parent / f"{deck}.log").open("w") as log:
            subprocess.run([sys.executable, str(a.src / "tools/evaluate_checkpoint.py"), "--checkpoint", a.checkpoint,
                            "--device", "mps", "--output-dir", str(out), "--eval-workers", a.workers,
                            "--eval-batch-size", a.batch, "--mode", "greedy", "--deck", deck,
                            "--seed-file", str(seeds), "--training-manifest",
                            "ablations/v20/games_abcd/train_seeds.json"],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        s = json.loads((out / "summary.json").read_text())
        print(f"{deck} {s['wins']}/{s['games']}", flush=True)
    if a.ref:
        compare(a.name, a.ref)


if __name__ == "__main__":
    main()
