"""Paired A/B of teacher fixes on the same seeds.

usage: teacher_ab.py OUT_DIR --arm none [--games 3000] [--seed-start 5000000] [--workers 15]
       teacher_ab.py OUT_DIR --arm rebate --only-held j_mail      (seeds where the 'none' arm held it)
       teacher_ab.py OUT_DIR --report

A fix only acts while its Joker is held, and everything before is identical, so a seed whose
baseline game never held the Joker plays out identically under the fix. The fix arms therefore run
only on seeds where the baseline held the relevant Joker; every other seed counts as a tie.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")
WATCH = ("j_mail", "j_castle", "j_runner")


def play(task):
    seed, arm = task
    os.environ["PYLATRO_TEACHER_FIXES"] = arm
    from pylatro import load_game_data
    from pylatro_agent.heuristic import HeuristicAgent
    from pylatro_agent.training.fast_runner import FastRunner

    global _DATA
    if "_DATA" not in globals():
        _DATA = load_game_data()
    deck = DECKS[seed % len(DECKS)]
    runner = FastRunner(seed, _DATA, win_ante=8, deck_key=deck, stake=1)
    agent = HeuristicAgent(shop_policy="search", grow_scalers=True, fixes=arm)
    held, peak = set(), {}
    while not runner.done:
        mask = runner.compute_mask()
        runner.step(int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score)))
        for j in runner.state.jokers:
            if j.center_key in WATCH:
                held.add(j.center_key)
                if j.center_key == "j_runner":
                    peak["runner_chips"] = max(peak.get("runner_chips", 0), int((j.extra or {}).get("chips", 0)
                                                                                  if isinstance(j.extra, dict) else 0))
    return dict(seed=seed, deck=deck, arm=arm, won=bool(runner.won), max_ante=int(runner.max_ante),
                held=sorted(held), **peak)


def report(out: Path):
    rows = {}
    for f in out.glob("*.jsonl"):
        for line in f.open():
            r = json.loads(line)
            rows.setdefault(r["arm"], {})[r["seed"]] = r
    base = rows.get("none", {})
    print(f"baseline: {len(base)} games, {sum(r['won'] for r in base.values())} wins")
    for arm, rs in sorted(rows.items()):
        if arm == "none":
            continue
        k = rs.keys() & base.keys()
        a = sum(rs[s]["won"] and not base[s]["won"] for s in k)
        b = sum(base[s]["won"] and not rs[s]["won"] for s in k)
        da = sum(rs[s]["max_ante"] - base[s]["max_ante"] for s in k)
        z = (a - b) / math.sqrt(a + b) if a + b else 0.0
        print(f"  {arm:22s} on {len(k):4d} affected seeds: wins {sum(rs[s]['won'] for s in k)} vs {sum(base[s]['won'] for s in k)}"
              f"  only-fix {a} only-base {b}  z={z:+.2f}  Δante/game {da / max(len(k), 1):+.3f}"
              f"  => over all {len(base)} seeds: {100 * (a - b) / max(len(base), 1):+.2f} pts")
        if "runner" in arm:
            rc = [rs[s].get("runner_chips", 0) for s in k if "j_runner" in rs[s]["held"]]
            bc = [base[s].get("runner_chips", 0) for s in k if "j_runner" in base[s]["held"]]
            if rc and bc:
                print(f"      peak Runner chips: fix {sum(rc) / len(rc):.0f} vs base {sum(bc) / len(bc):.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--arm", default="none")
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--seed-start", type=int, default=5_000_000)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--only-held", default="", help="comma list: run only seeds where the 'none' arm held any of these")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.report:
        return report(a.out)
    path = a.out / f"{a.arm.replace(',', '+')}.jsonl"
    done = {json.loads(line)["seed"] for line in path.open()} if path.exists() else set()
    seeds = range(a.seed_start, a.seed_start + a.games)
    if a.only_held:
        want = set(a.only_held.split(","))
        base = [json.loads(line) for line in (a.out / "none.jsonl").open()]
        seeds = sorted(r["seed"] for r in base if want & set(r["held"]))
    tasks = [(s, a.arm) for s in seeds if s not in done]
    t0, n, wins = time.monotonic(), 0, 0
    pool = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with path.open("a") as f:
            for fut in as_completed([pool.submit(play, t) for t in tasks]):
                try:
                    r = fut.result()
                except Exception as exc:  # one crash must not end the run
                    print(f"game failed: {exc!r}", flush=True)
                    continue
                f.write(json.dumps(r) + "\n")
                f.flush()
                n += 1
                wins += r["won"]
                if n % 100 == 0:
                    print(f"{a.arm}: {n}/{len(tasks)} games, {wins} wins, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
