"""Winner's-curse check for rollout_eval: re-score each decision's best-looking alternative on fresh reseeds.

usage: verify_best.py PILOT_DIR [--r 32] [--workers 10]       writes PILOT_DIR/verify.jsonl
       verify_best.py PILOT_DIR --report

The teacher is deterministic, so replaying the seed with it reaches the same shop state (checked by
the shop index and the teacher's action). Fresh tags ("v<shop_idx>.<r>") give futures independent of
the pilot's, so the selection that picked the alternative cannot inflate this estimate.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rollout_eval import _finish, _reseed, _teacher


def task_list(pilot: Path):
    out = []
    for line in (pilot / "decisions.jsonl").open():
        d = json.loads(line)
        tw = np.mean(d["wins"][0])
        means = [np.mean(w) for w in d["wins"]]
        ci = int(np.argmax(means[1:])) + 1
        if means[ci] > tw:
            out.append(dict(seed=d["seed"], deck=d["deck"], shop_idx=d["shop_idx"], ante=d["ante"],
                            teacher=d["cands"][0], alt=d["cands"][ci], alt_type=d["types"][ci],
                            pilot_teacher=tw, pilot_alt=means[ci]))
    return out


def run(task_r):
    t, n_roll = task_r
    from pylatro import load_game_data
    from pylatro_agent.constants import SubPhase
    from pylatro_agent.training.fast_runner import FastRunner

    global _DATA
    if "_DATA" not in globals():
        _DATA = load_game_data()
    data = _DATA
    runner = FastRunner(t["seed"], data, win_ante=8, deck_key=t["deck"], stake=1)
    agent = _teacher()
    shop_idx = 0
    while True:
        mask = runner.compute_mask()
        action = int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score))
        if runner.sub_phase == SubPhase.SHOP:
            if shop_idx == t["shop_idx"]:
                assert action == t["teacher"], f"replay diverged at seed {t['seed']}"
                break
            shop_idx += 1
        runner.step(action)
    res = {"teacher": [], "alt": []}
    for r in range(n_roll):
        for side in ("teacher", "alt"):
            child = copy.deepcopy(runner, {id(data): data})
            child.step(t[side])
            _reseed(child, f"v{shop_idx}.{r}")
            w, _ = (bool(child.won), int(child.max_ante)) if child.done else _finish(child)
            res[side].append(int(w))
    return dict(t, v_teacher=res["teacher"], v_alt=res["alt"])


def report(pilot: Path):
    rows = [json.loads(line) for line in (pilot / "verify.jsonl").open()]
    d = np.array([np.mean(r["v_alt"]) - np.mean(r["v_teacher"]) for r in rows])
    p = np.array([r["pilot_alt"] - r["pilot_teacher"] for r in rows])
    per = np.concatenate([np.array(r["v_alt"]) - np.array(r["v_teacher"]) for r in rows])
    se = per.std(ddof=1) / math.sqrt(len(per))
    print(f"{len(rows)} decisions: pilot advantage {p.mean():+.3f} -> fresh advantage {d.mean():+.3f} ± {se:.3f} "
          f"(z {d.mean() / se:+.2f})")
    print(f"  share still better {np.mean(d > 0):.2f}, worse {np.mean(d < 0):.2f}; corr(pilot, fresh) "
          f"{np.corrcoef(p, d)[0, 1]:.2f}")
    for lo in (0.125, 0.25, 0.375):
        sel = p >= lo
        if sel.any():
            print(f"  pilot adv >= {lo:.3f}: n={sel.sum():3d}, fresh {d[sel].mean():+.3f}")
    kinds = sorted({r["alt_type"] for r in rows})
    for k in kinds:
        sel = np.array([r["alt_type"] == k for r in rows])
        print(f"  {k:22s} n={sel.sum():3d} fresh {d[sel].mean():+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pilot", type=Path)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.pilot)
    path = a.pilot / "verify.jsonl"
    done = set()
    if path.exists():
        done = {(r["seed"], r["shop_idx"]) for r in map(json.loads, path.open())}
    tasks = [t for t in task_list(a.pilot) if (t["seed"], t["shop_idx"]) not in done]
    print(f"{len(tasks)} decisions to verify", flush=True)
    pool = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with path.open("a") as f:
            for n, fut in enumerate(as_completed([pool.submit(run, (t, a.r)) for t in tasks]), 1):
                try:
                    f.write(json.dumps(fut.result()) + "\n")
                    f.flush()
                except Exception as exc:  # one crash must not end the run
                    print(f"failed: {exc!r}", flush=True)
                print(f"{n}/{len(tasks)}", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
