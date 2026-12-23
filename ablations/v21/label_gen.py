"""Shop labels for expert iteration: few ranked candidates, reseeded paired rollouts, losers dropped early.

usage: label_gen.py OUT_DIR [--games 2000] [--seed-start 6100000] [--p 0.05] [--workers 10]
       label_gen.py OUT_DIR --report

Candidates at a sampled shop decision: the teacher's action, leave, reroll, and the buy/sell the
teacher's own shop search scores highest among the rest (up to 4). Every candidate gets 8 paired
rollouts (rollout r reseeds the run RNG with the same tag for every candidate, so differences are
on common futures); alternatives more than DROP behind the teacher stop there. Survivors go to 24
rollouts, and to 40 while the best alternative is within CLOSE of the teacher. The continuation
policy is the teacher (round 0 of expert iteration).

Writes OUT/labels.jsonl (per decision: cands, types, wins[c] = list of 0/1 per rollout, variable
length) and OUT/obs/<seed>.pkl with (obs_before_decision, mask, cands, shop_idx).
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

from rollout_eval import DECKS, _finish, _reseed, _teacher

STAGES = (8, 24, 40)
DROP = 0.125
CLOSE = 0.10


def _candidates(agent, state, mask, action, types):
    from pylatro_agent.shop_gain_targets import shop_search_gains

    cands = [action]
    for kind in ("shop_leave", "shop_reroll"):
        cands += [a for a, t in types.items() if t == kind and a != action][:1]
    gains = shop_search_gains(agent._get_shop_search(), state, mask, agent)
    ranked = sorted((g, a) for a, g in gains.items() if a not in cands and a in types and not math.isnan(g))
    if ranked:
        cands.append(ranked[-1][1])
    return cands


def _rollout(runner, data, a, tag):
    child = copy.deepcopy(runner, {id(data): data})
    child.step(a)
    _reseed(child, tag)
    return int(child.won) if child.done else int(_finish(child)[0])


def play(task):
    seed, deck, p, out_dir = task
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
    rng = np.random.default_rng(seed * 7919 + 31)
    t0 = time.monotonic()
    runner = FastRunner(seed, data, win_ante=8, deck_key=deck, stake=1)
    agent = _teacher()
    labels, obs, shop_idx, n_roll = [], [], 0, 0
    while not runner.done:
        mask = runner.compute_mask()
        action = int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score))
        if runner.sub_phase == SubPhase.SHOP and rng.random() < p:
            types = {int(a): decode_action(int(a)).action_type.value for a in np.flatnonzero(mask)}
            cands = _candidates(agent, runner.state, mask, action, types)
            if len(cands) > 1:
                wins = [[] for _ in cands]
                alive = list(range(len(cands)))
                lo = 0
                for stage, hi in enumerate(STAGES):
                    for r in range(lo, hi):
                        for ci in alive:
                            wins[ci].append(_rollout(runner, data, cands[ci], f"{shop_idx}.{r}"))
                            n_roll += 1
                    lo = hi
                    t = np.mean(wins[0])
                    alive = [0] + [ci for ci in alive[1:] if np.mean(wins[ci]) - t > -DROP]
                    if len(alive) == 1:
                        break
                    if stage == 1 and max(np.mean(wins[ci]) for ci in alive[1:]) - t < -CLOSE:
                        break
                labels.append(dict(shop_idx=shop_idx, ante=int(runner.state.round_resets.ante),
                                   dollars=int(runner.state.dollars), jokers=len(runner.state.jokers),
                                   cands=cands, types=[types[a] for a in cands], wins=wins))
                obs.append((_build_obs(runner, tok), mask.copy(), cands, shop_idx))
        if runner.sub_phase == SubPhase.SHOP:
            shop_idx += 1
        runner.step(action)
    with open(Path(out_dir) / "obs" / f"{seed}.pkl", "wb") as f:
        pickle.dump(obs, f, protocol=pickle.HIGHEST_PROTOCOL)
    for d in labels:
        d.update(seed=seed, deck=deck, game_won=bool(runner.won))
    return dict(seed=seed, won=bool(runner.won), shops=shop_idx, rollouts=n_roll,
                sec=round(time.monotonic() - t0, 1), labels=labels)


def report(out: Path):
    ds = [json.loads(line) for line in (out / "labels.jsonl").open()]
    games = [json.loads(line) for line in (out / "games.jsonl").open()]
    print(f"{len(games)} games, {len(ds)} decisions, {sum(g['rollouts'] for g in games)} rollouts "
          f"({sum(g['rollouts'] for g in games) / max(len(ds), 1):.0f}/decision)")
    deep = [d for d in ds if max(len(w) for w in d["wins"][1:]) >= STAGES[1]]
    print(f"decisions with an alternative past stage 1: {len(deep)}")
    better = []
    for d in ds:
        t = np.array(d["wins"][0])
        for ci in range(1, len(d["cands"])):
            w = np.array(d["wins"][ci])
            if len(w) >= STAGES[1]:
                diff = w - t[: len(w)]
                se = diff.std(ddof=1) / math.sqrt(len(w)) if diff.std() > 0 else 1.0
                better.append((diff.mean(), diff.mean() / se, d["types"][ci]))
    if better:
        b = np.array([x[0] for x in better])
        z = np.array([x[1] for x in better])
        print(f"surviving alternatives: {len(b)}, mean diff {b.mean():+.3f}, z>2: {(z > 2).sum()}, z<-2: {(z < -2).sum()}")
        for kind in sorted({x[2] for x in better}):
            v = [x[0] for x in better if x[2] == kind]
            print(f"  {kind:22s} n={len(v):4d} mean diff {np.mean(v):+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--seed-start", type=int, default=6_100_000)
    ap.add_argument("--p", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.out)
    (a.out / "obs").mkdir(parents=True, exist_ok=True)
    games_path = a.out / "games.jsonl"
    done = {json.loads(line)["seed"] for line in games_path.open()} if games_path.exists() else set()
    tasks = [(s, DECKS[s % len(DECKS)], a.p, str(a.out))
             for s in range(a.seed_start, a.seed_start + a.games) if s not in done]
    t0, n, nd = time.monotonic(), 0, 0
    pool = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with games_path.open("a") as g, (a.out / "labels.jsonl").open("a") as lf:
            for fut in as_completed([pool.submit(play, t) for t in tasks]):
                try:
                    game = fut.result()
                except Exception as exc:  # one crash must not end the run
                    print(f"game failed: {exc!r}", flush=True)
                    continue
                for d in game.pop("labels"):
                    lf.write(json.dumps(d) + "\n")
                    nd += 1
                lf.flush()
                g.write(json.dumps(game) + "\n")
                g.flush()
                n += 1
                print(f"{n}/{len(tasks)} games, {nd} decisions, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
