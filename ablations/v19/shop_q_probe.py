"""Does the critic rank shop actions sensibly *within* a shop?

usage: shop_q_probe.py CHECKPOINT OUT_DIR [--games 300] [--seed-start 4600000] [--workers 12] [--device mps]

Workers play V68 teacher games. At every shop decision they apply each legal shop action to a
copy of the runner (the engine's RNG lives in the state, so every child is exact, rerolls and
packs included) and return the observations of the current state and of every child. The main
process scores them with the checkpoint's critic on the GPU and writes one JSON row per shop
decision: the teacher's action, the teacher's own shop-search gains, and P(win) / E[ante] of
every child. Nothing here changes training; it is a measurement.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")


def play(task):
    seed, deck = task
    from pylatro import load_game_data
    from pylatro_agent.action import decode_action
    from pylatro_agent.constants import SubPhase
    from pylatro_agent.heuristic import HeuristicAgent
    from pylatro_agent.shop_gain_targets import shop_search_gains
    from pylatro_agent.tokenizer import Tokenizer
    from pylatro_agent.training.fast_generate import _build_obs
    from pylatro_agent.training.fast_runner import FastRunner
    from pylatro_agent.vocab import build_vocab

    torch.set_num_threads(1)
    import faulthandler
    import os
    if os.environ.get("PROBE_TRACE_DIR"):
        faulthandler.dump_traceback_later(
            90, repeat=True, file=open(f"{os.environ['PROBE_TRACE_DIR']}/w{os.getpid()}.txt", "a"))
    global _CTX
    if "_CTX" not in globals():
        data = load_game_data()
        _CTX = (data, Tokenizer(vocab=build_vocab(data)))
    data, tok = _CTX
    runner = FastRunner(seed, data, win_ante=8, deck_key=deck, stake=1)
    agent = HeuristicAgent(shop_policy="search", grow_scalers=True)
    decisions = []
    t = time.monotonic()
    while not runner.done:
        mask = runner.compute_mask()
        action = int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score))
        if runner.sub_phase == SubPhase.SHOP:
            gains = shop_search_gains(agent._get_shop_search(), runner.state, mask, agent)
            legal = [int(a) for a in np.flatnonzero(mask)]
            children = []
            for a in legal:
                clone = copy.deepcopy(runner, {id(data): data})
                clone.step(a)
                children.append((a, decode_action(a).action_type.value, None if clone.done else _build_obs(clone, tok),
                                 bool(clone.done), bool(clone.won)))
            decisions.append({
                "ante": int(runner.state.round_resets.ante),
                "dollars": int(runner.state.dollars),
                "jokers": len(runner.state.jokers),
                "teacher": action,
                "gains": {str(k): float(v) for k, v in gains.items()},
                "obs": _build_obs(runner, tok),
                "children": children,
            })
        runner.step(action)
    return dict(seed=seed, deck=deck, won=bool(runner.won), max_ante=int(runner.max_ante),
                sec=round(time.monotonic() - t, 1), decisions=decisions)


def _clamp_ante(scalars):
    scalars = scalars.copy()
    scalars[2] = min(max(scalars[2], 1), 8)
    return scalars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed-start", type=int, default=4_600_000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    a = ap.parse_args()

    from pylatro import load_game_data
    from pylatro_agent.training.ppo_observations import _obs_dicts_to_batch
    from pylatro_agent.training.ppo_policy import _grammar_distribution
    from pylatro_agent.transfer import load_policy
    from pylatro_agent.vocab import build_vocab

    device = torch.device(a.device)
    model, _, _ = load_policy(a.checkpoint, build_vocab(load_game_data()), device)

    @torch.inference_mode()
    def critic(obs_list):
        out = []
        # Hieroglyph/Petroglyph can take a child to Ante 0; the critic supports Antes 1-8 only.
        obs_list = [dict(o, scalars=_clamp_ante(o["scalars"])) for o in obs_list]
        for i in range(0, len(obs_list), 128):
            batch = _obs_dicts_to_batch(obs_list[i:i + 128], device)
            _, value = _grammar_distribution(model, batch)
            probs = value["outcome_probabilities"].float().cpu().numpy()
            out.extend((float(p[-1]), float((p * np.arange(1, len(p) + 1)).sum())) for p in probs)
        return out

    a.out.mkdir(parents=True, exist_ok=True)
    done_seeds = set()
    rows_path = a.out / "shop_decisions.jsonl"
    if rows_path.exists():
        done_seeds = {json.loads(line)["seed"] for line in rows_path.open()}
    tasks = [(s, DECKS[s % len(DECKS)]) for s in range(a.seed_start, a.seed_start + a.games) if s not in done_seeds]
    t0 = time.monotonic()
    pool = ProcessPoolExecutor(max_workers=a.workers)
    try:
        _drain(pool, tasks, critic, rows_path, t0)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _drain(pool, tasks, critic, rows_path, t0):
    n = 0
    with rows_path.open("a") as f:
        for fut in as_completed([pool.submit(play, task) for task in tasks]):
            try:
                game = fut.result()
            except Exception as exc:  # one teacher crash must not end the probe
                print(f"game failed: {exc!r}", flush=True)
                continue
            obs = []
            for d in game["decisions"]:
                obs.append(d["obs"])
                obs.extend(c[2] for c in d["children"] if c[2] is not None)
            scores = iter(critic(obs)) if obs else iter(())
            for d in game["decisions"]:
                cur = next(scores)
                kids = []
                for action, kind, child_obs, done, won in d["children"]:
                    if child_obs is None:
                        pw, ea = (1.0 if won else 0.0), float(game["max_ante"])
                    else:
                        pw, ea = next(scores)
                    kids.append({"a": action, "type": kind, "pwin": pw, "eante": ea})
                f.write(json.dumps({
                    "seed": game["seed"], "deck": game["deck"], "won": game["won"], "max_ante": game["max_ante"],
                    "ante": d["ante"], "dollars": d["dollars"], "jokers": d["jokers"], "teacher": d["teacher"],
                    "gains": d["gains"], "cur_pwin": cur[0], "cur_eante": cur[1], "children": kids,
                }) + "\n")
            f.flush()
            n += 1
            if n % 10 == 0:
                print(f"{n}/{len(tasks)} games, {(time.monotonic() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
