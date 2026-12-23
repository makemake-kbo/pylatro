"""Reseeded-rollout values for shop decisions: the evaluator behind shop expert iteration.

usage: rollout_eval.py OUT_DIR [--games 100] [--seed-start 6000000] [--p 0.03] [--k 6] [--r 8] [--workers 10]
       rollout_eval.py OUT_DIR --report

The teacher plays each game. At a random subset of shop decisions (probability --p) we take the
teacher's action plus up to k-1 other legal shop actions (leave / reroll / buy / sell, leave always
included) and, for each candidate, play R continuations with the teacher. Continuation r reseeds the
run RNG with the same tag for every candidate, so candidates are compared on common random numbers
(paired), while different r give independent futures. Without a reseed the engine replays one fixed
future, which is why single counterfactuals were so noisy.

Writes OUT/decisions.jsonl (per decision: candidates, their action types, wins[r] and antes[r]) and
OUT/obs/<seed>.pkl with (obs_before_decision, mask, candidates) for training a shop head.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")
CAND_TYPES = ("shop_leave", "shop_reroll", "shop_buy", "shop_sell_joker", "shop_sell_consumable")


def _teacher():
    from pylatro_agent.heuristic import HeuristicAgent
    return HeuristicAgent(shop_policy="search", grow_scalers=True)


def _finish(runner):
    agent = _teacher()
    while not runner.done:
        mask = runner.compute_mask()
        runner.step(int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score)))
    return bool(runner.won), int(runner.max_ante)


def _reseed(runner, tag):
    from pylatro.rng import pseudohash
    p = runner.state.pseudorandom
    p.seed = f"{p.seed}#{tag}"
    p.hashed_seed = pseudohash(p.seed)


def play(task):
    seed, deck, p, k, n_roll, out_dir = task
    import torch
    from pylatro import load_game_data
    from pylatro_agent.action import decode_action
    from pylatro_agent.constants import SubPhase
    from pylatro_agent.tokenizer import Tokenizer
    from pylatro_agent.training.fast_generate import _build_obs
    from pylatro_agent.training.fast_runner import FastRunner
    from pylatro_agent.vocab import build_vocab

    torch.set_num_threads(1)
    global _CTX
    if "_CTX" not in globals():
        data = load_game_data()
        _CTX = (data, Tokenizer(vocab=build_vocab(data)))
    data, tok = _CTX
    rng = np.random.default_rng(seed * 7919 + 23)
    t = time.monotonic()
    runner = FastRunner(seed, data, win_ante=8, deck_key=deck, stake=1)
    agent = _teacher()
    decisions, obs, shop_idx = [], [], 0
    while not runner.done:
        mask = runner.compute_mask()
        action = int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score))
        if runner.sub_phase == SubPhase.SHOP:
            legal = [int(a) for a in np.flatnonzero(mask)]
            types = {a: decode_action(a).action_type.value for a in legal}
            others = [a for a in legal if a != action and types[a] in CAND_TYPES]
            if others and rng.random() < p:
                leave = [a for a in others if types[a] == "shop_leave"]
                rest = [a for a in others if types[a] != "shop_leave"]
                rng.shuffle(rest)
                cands = [action] + leave + rest
                cands = cands[:k]
                wins = [[0] * n_roll for _ in cands]
                antes = [[0] * n_roll for _ in cands]
                for r in range(n_roll):
                    tag = f"{shop_idx}.{r}"
                    for ci, a in enumerate(cands):
                        child = copy.deepcopy(runner, {id(data): data})
                        child.step(a)
                        _reseed(child, tag)
                        w, m = (bool(child.won), int(child.max_ante)) if child.done else _finish(child)
                        wins[ci][r], antes[ci][r] = int(w), m
                decisions.append(dict(
                    shop_idx=shop_idx, ante=int(runner.state.round_resets.ante), dollars=int(runner.state.dollars),
                    jokers=len(runner.state.jokers), n_legal=len(legal),
                    cands=cands, types=[types[a] for a in cands], wins=wins, antes=antes))
                obs.append((_build_obs(runner, tok), mask.copy(), cands))
            shop_idx += 1
        runner.step(action)
    with open(Path(out_dir) / "obs" / f"{seed}.pkl", "wb") as f:
        pickle.dump(obs, f, protocol=pickle.HIGHEST_PROTOCOL)
    for d in decisions:
        d.update(seed=seed, deck=deck, game_won=bool(runner.won), game_max_ante=int(runner.max_ante))
    return dict(seed=seed, won=bool(runner.won), shops=shop_idx, sec=round(time.monotonic() - t, 1),
                decisions=decisions)


def report(out: Path):
    ds = [json.loads(line) for line in (out / "decisions.jsonl").open()]
    if not ds:
        print("no decisions yet")
        return
    R = len(ds[0]["wins"][0])
    print(f"{len(ds)} decisions, {sum(len(d['cands']) for d in ds)} candidates, R={R} rollouts each")
    teacher_rate = np.mean([np.mean(d["wins"][0]) for d in ds])
    print(f"teacher-action rollout win rate {teacher_rate:.3f}")
    # Paired candidate-minus-teacher differences.
    diffs, first, second, by_type = [], [], [], {}
    best_sig = best_any = 0
    for d in ds:
        tw = np.array(d["wins"][0])
        best = None
        for ci in range(1, len(d["cands"])):
            cw = np.array(d["wins"][ci])
            delta = cw - tw
            diffs.append(delta.mean())
            first.append(delta[: R // 2].mean())
            second.append(delta[R // 2:].mean())
            by_type.setdefault(d["types"][ci], []).append(delta.mean())
            sd = delta.std(ddof=1) if R > 1 else 0.0
            z = delta.mean() / (sd / math.sqrt(R)) if sd > 0 else 0.0
            if best is None or delta.mean() > best[0]:
                best = (delta.mean(), z)
        if best and best[0] > 0:
            best_any += 1
            best_sig += best[1] > 2
    diffs, first, second = map(np.array, (diffs, first, second))
    print(f"alt - teacher win diff: mean {diffs.mean():+.3f}, share of alternatives worse {np.mean(diffs < 0):.2f}, "
          f"better {np.mean(diffs > 0):.2f}, tied {np.mean(diffs == 0):.2f}")
    for kind, v in sorted(by_type.items()):
        print(f"  {kind:22s} n={len(v):4d} mean diff {np.mean(v):+.3f}  better {np.mean(np.array(v) > 0):.2f}")
    r_half = np.corrcoef(first, second)[0, 1] if first.std() > 0 and second.std() > 0 else float("nan")
    # Spearman-Brown: reliability of the full-R estimate and the R needed for reliability 0.8.
    rel = 2 * r_half / (1 + r_half) if r_half > -1 else float("nan")
    need = R * (0.8 * (1 - rel)) / (0.2 * rel) if rel > 0 else float("inf")
    print(f"split-half corr {r_half:.3f} -> reliability at R={R}: {rel:.3f}; R for reliability 0.8 ≈ {need:.0f}")
    print(f"decisions where some alternative beats the teacher: {best_any}/{len(ds)}; with z>2: {best_sig}/{len(ds)}")
    flips = np.mean([np.ptp([np.mean(w) for w in d["wins"]]) > 0 for d in ds])
    print(f"decisions where candidates differ at all: {flips:.2f}")
    for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 9)):
        sub = [d for d in ds if lo <= d["ante"] <= hi]
        if sub:
            spread = np.mean([np.ptp([np.mean(w) for w in d["wins"]]) for d in sub])
            print(f"  ante {lo}-{hi}: n={len(sub):3d}, mean best-worst spread {spread:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=6_000_000)
    ap.add_argument("--p", type=float, default=0.03)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.out)
    (a.out / "obs").mkdir(parents=True, exist_ok=True)
    games_path = a.out / "games.jsonl"
    done = {json.loads(line)["seed"] for line in games_path.open()} if games_path.exists() else set()
    tasks = [(s, DECKS[s % len(DECKS)], a.p, a.k, a.r, str(a.out))
             for s in range(a.seed_start, a.seed_start + a.games) if s not in done]
    t0, n, nd = time.monotonic(), 0, 0
    pool = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with games_path.open("a") as g, (a.out / "decisions.jsonl").open("a") as df:
            for fut in as_completed([pool.submit(play, t) for t in tasks]):
                try:
                    game = fut.result()
                except Exception as exc:  # one crash must not end the run
                    print(f"game failed: {exc!r}", flush=True)
                    continue
                for d in game.pop("decisions"):
                    df.write(json.dumps(d) + "\n")
                    nd += 1
                df.flush()
                g.write(json.dumps(game) + "\n")
                g.flush()
                n += 1
                print(f"{n}/{len(tasks)} games, {nd} decisions, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
