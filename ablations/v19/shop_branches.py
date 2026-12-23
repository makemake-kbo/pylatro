"""Counterfactual shop labels: branch off the teacher at shop decisions and play both sides out.

usage: shop_branches.py OUT_DIR [--games 600] [--seed-start 4700000] [--p 0.12] [--workers 14] [--check]

The teacher (V68) plays each game. At a random subset of shop decisions (probability --p) a copy of
the runner takes one alternative shop action instead (type chosen uniformly among buy / leave /
reroll that differ from the teacher's, then an action within the type), and the teacher plays that
copy to the end. The engine's RNG lives in the state and the teacher is deterministic, so the main
game *is* the teacher-side continuation: outcome(alt) - outcome(teacher) is a paired, common-random-
numbers advantage of the deviation. --check replays the teacher side from a copy once per game and
asserts it reproduces the main game.

Writes OUT/branches.jsonl (one row per branch, outcomes only) and OUT/obs/<seed>.pkl holding the
observation after the teacher's action and after the alternative, for training a critic on them.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")
ALT_TYPES = ("shop_buy", "shop_leave", "shop_reroll")


def _finish(runner, agent_cls):
    from pylatro_agent.heuristic import HeuristicAgent  # noqa: F401
    agent = agent_cls(shop_policy="search", grow_scalers=True)
    while not runner.done:
        mask = runner.compute_mask()
        runner.step(int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score)))
    return bool(runner.won), int(runner.max_ante)


def play(task):
    seed, deck, p, check, out_dir = task
    import torch
    from pylatro import load_game_data
    from pylatro_agent.action import decode_action
    from pylatro_agent.constants import SubPhase
    from pylatro_agent.heuristic import HeuristicAgent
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
    rng = np.random.default_rng(seed * 7919 + 17)
    t = time.monotonic()
    runner = FastRunner(seed, data, win_ante=8, deck_key=deck, stake=1)
    agent = HeuristicAgent(shop_policy="search", grow_scalers=True)
    branches, obs, checked, shop_idx = [], [], None, 0
    while not runner.done:
        mask = runner.compute_mask()
        action = int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score))
        if runner.sub_phase == SubPhase.SHOP:
            legal = [int(a) for a in np.flatnonzero(mask)]
            by_type: dict[str, list[int]] = {}
            for a in legal:
                kind = decode_action(a).action_type.value
                if kind in ALT_TYPES and a != action:
                    by_type.setdefault(kind, []).append(a)
            if by_type and rng.random() < p:
                kind = sorted(by_type)[rng.integers(len(by_type))]
                alt = by_type[kind][rng.integers(len(by_type[kind]))]
                if check and checked is None:
                    twin = copy.deepcopy(runner, {id(data): data})
                    twin.step(action)
                    checked = _finish(twin, HeuristicAgent)
                tchild = copy.deepcopy(runner, {id(data): data})
                tchild.step(action)
                achild = copy.deepcopy(runner, {id(data): data})
                achild.step(alt)
                ob_t = None if tchild.done else _build_obs(tchild, tok)
                ob_a = None if achild.done else _build_obs(achild, tok)
                won_a, ante_a = (bool(achild.won), int(achild.max_ante)) if achild.done else _finish(achild, HeuristicAgent)
                branches.append(dict(
                    shop_idx=shop_idx, ante=int(runner.state.round_resets.ante), dollars=int(runner.state.dollars),
                    jokers=len(runner.state.jokers), n_legal=len(legal),
                    teacher=action, teacher_type=decode_action(action).action_type.value,
                    alt=alt, alt_type=kind, alt_won=won_a, alt_max_ante=ante_a))
                obs.append((ob_t, ob_a))
            shop_idx += 1
        runner.step(action)
    won, max_ante = bool(runner.won), int(runner.max_ante)
    if checked is not None and checked != (won, max_ante):
        raise RuntimeError(f"seed {seed}: teacher replay {checked} != main game {(won, max_ante)}")
    with open(Path(out_dir) / "obs" / f"{seed}.pkl", "wb") as f:
        pickle.dump(obs, f, protocol=pickle.HIGHEST_PROTOCOL)
    for b in branches:
        b.update(seed=seed, deck=deck, won=won, max_ante=max_ante)
    return dict(seed=seed, won=won, max_ante=max_ante, shops=shop_idx, sec=round(time.monotonic() - t, 1),
                branches=branches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--seed-start", type=int, default=4_700_000)
    ap.add_argument("--p", type=float, default=0.12)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    (a.out / "obs").mkdir(parents=True, exist_ok=True)
    games_path = a.out / "games.jsonl"
    done = {json.loads(line)["seed"] for line in games_path.open()} if games_path.exists() else set()
    tasks = [(s, DECKS[s % len(DECKS)], a.p, a.check, str(a.out))
             for s in range(a.seed_start, a.seed_start + a.games) if s not in done]
    t0, n, nb = time.monotonic(), 0, 0
    pool = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with games_path.open("a") as g, (a.out / "branches.jsonl").open("a") as bf:
            for fut in as_completed([pool.submit(play, t) for t in tasks]):
                try:
                    game = fut.result()
                except Exception as exc:  # one crash must not end the run
                    print(f"game failed: {exc!r}", flush=True)
                    continue
                for b in game.pop("branches"):
                    bf.write(json.dumps(b) + "\n")
                    nb += 1
                bf.flush()
                g.write(json.dumps(game) + "\n")
                g.flush()
                n += 1
                if n % 10 == 0:
                    print(f"{n}/{len(tasks)} games, {nb} branches, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
