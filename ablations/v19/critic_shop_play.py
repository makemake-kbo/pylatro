"""Decisive test of critic shop labels: V68 plays, but the critic may overrule it in the shop.

usage: critic_shop_play.py CHECKPOINT OUT_DIR --margin 0.03 [--types shop_buy,shop_leave,shop_reroll]
                           [--games 600] [--seed-start 4600000] [--workers 12] [--device mps]

At each shop decision every legal action is applied to a runner copy (exact: the RNG lives in the
state) and scored by the critic's P(win). If the best allowed action beats the teacher's own choice
by more than --margin, it is played instead. --margin inf reproduces the pure teacher, so the same
seeds give a paired comparison. Workers ask the main process for critic scores over queues, so one
GPU model serves every worker.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import queue
import time
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent))

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")


def worker(wid, seeds, margin, types, requests, reply, results, k_std=0.0):
    from pylatro import load_game_data
    from pylatro_agent.action import decode_action
    from pylatro_agent.constants import SubPhase
    from pylatro_agent.heuristic import HeuristicAgent
    from pylatro_agent.tokenizer import Tokenizer
    from pylatro_agent.training.fast_generate import _build_obs
    from pylatro_agent.training.fast_runner import FastRunner
    from pylatro_agent.vocab import build_vocab

    torch.set_num_threads(1)
    data = load_game_data()
    tok = Tokenizer(vocab=build_vocab(data))
    for seed in seeds:
        deck = DECKS[seed % len(DECKS)]
        try:
            runner = FastRunner(seed, data, win_ante=8, deck_key=deck, stake=1)
            agent = HeuristicAgent(shop_policy="search", grow_scalers=True)
            shops = overrides = 0
            override_types: dict[str, int] = {}
            while not runner.done:
                mask = runner.compute_mask()
                action = int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score))
                if runner.sub_phase == SubPhase.SHOP and math.isfinite(margin):
                    legal = [int(a) for a in np.flatnonzero(mask)]
                    if len(legal) > 1:
                        shops += 1
                        kids, obs = [], []
                        for a in legal:
                            clone = copy.deepcopy(runner, {id(data): data})
                            clone.step(a)
                            kind = decode_action(a).action_type.value
                            if clone.done:
                                kids.append((a, kind, (1.0 if clone.won else 0.0, 0.0)))
                            else:
                                kids.append((a, kind, None))
                                obs.append(_build_obs(clone, tok))
                        requests.put((wid, obs))
                        scores = iter(reply.get())
                        kids = [(a, kind, p if p is not None else next(scores)) for a, kind, p in kids]
                        # Each score is (mean, std) over critic members; one critic gives std 0.
                        teacher_p = next(p[0] for a, _k, p in kids if a == action)
                        allowed = [k for k in kids if k[1] in types and k[0] != action]
                        best = max(allowed, key=lambda k: k[2][0] - k_std * k[2][1]) if allowed else None
                        if best is not None and best[2][0] - k_std * best[2][1] - teacher_p > margin:
                            overrides += 1
                            override_types[best[1]] = override_types.get(best[1], 0) + 1
                            action = best[0]
                runner.step(action)
            results.put(dict(seed=seed, deck=deck, won=bool(runner.won), max_ante=int(runner.max_ante),
                             shops=shops, overrides=overrides, override_types=override_types))
        except Exception as exc:  # one crash must not end the run
            results.put(dict(seed=seed, deck=deck, failed=repr(exc)))
    results.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--types", default="shop_buy,shop_leave,shop_reroll,shop_sell_joker,shop_sell_consumable")
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--seed-start", type=int, default=4_600_000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--ensemble", type=Path, help="critic_ensemble.py output; scores become mean - k*std")
    ap.add_argument("--k", type=float, default=1.0, help="std multiplier for the ensemble's lower bound")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out_path = a.out / "games.jsonl"
    done = {json.loads(line)["seed"] for line in out_path.open()} if out_path.exists() else set()
    seeds = [s for s in range(a.seed_start, a.seed_start + a.games) if s not in done]
    (a.out / "config.json").write_text(json.dumps(vars(a), default=str, indent=1))

    model = ensemble = None
    if math.isfinite(a.margin):
        from pylatro import load_game_data
        from pylatro_agent.transfer import load_policy
        from pylatro_agent.vocab import build_vocab
        if a.ensemble:
            from critic_ensemble import load_ensemble
            ensemble = load_ensemble(a.checkpoint, a.ensemble, torch.device(a.device))
        else:
            model, _, _ = load_policy(a.checkpoint, build_vocab(load_game_data()), torch.device(a.device))
    from pylatro_agent.training.ppo_observations import _obs_dicts_to_batch
    from pylatro_agent.training.ppo_policy import _grammar_distribution

    ctx = mp.get_context("spawn")
    requests, results = ctx.Queue(), ctx.Queue()
    replies = [ctx.Queue() for _ in range(a.workers)]
    types = set(a.types.split(","))
    procs = [ctx.Process(target=worker, args=(w, seeds[w::a.workers], a.margin, types, requests, replies[w], results,
                                                 a.k if a.ensemble else 0.0))
             for w in range(a.workers)]
    for p in procs:
        p.start()

    device = torch.device(a.device)
    live, n, wins, t0 = a.workers, 0, 0, time.monotonic()
    with out_path.open("a") as f, torch.inference_mode():
        while live:
            pending = []
            try:
                pending.append(requests.get(timeout=0.05))
                while len(pending) < 32:
                    pending.append(requests.get_nowait())
            except queue.Empty:
                pass
            if pending:
                flat = [o for _w, obs in pending for o in obs]
                # Hieroglyph/Petroglyph can take a child to Ante 0; the critic supports Antes 1-8 only.
                for o in flat:
                    o["scalars"] = o["scalars"].copy()
                    o["scalars"][2] = min(max(o["scalars"][2], 1), 8)
                probs = []
                for i in range(0, len(flat), 256):
                    batch = _obs_dicts_to_batch(flat[i:i + 256], device)
                    if ensemble is not None:
                        pw = ensemble(batch)[:, :, -1].float()
                        probs.extend(zip(pw.mean(0).cpu().tolist(), pw.std(0).cpu().tolist()))
                    else:
                        _, value = _grammar_distribution(model, batch)
                        probs.extend((p, 0.0) for p in value["outcome_probabilities"][:, -1].float().cpu().tolist())
                pos = 0
                for w, obs in pending:
                    replies[w].put(probs[pos:pos + len(obs)])
                    pos += len(obs)
            while True:
                try:
                    row = results.get_nowait()
                except queue.Empty:
                    break
                if row is None:
                    live -= 1
                    continue
                f.write(json.dumps(row) + "\n")
                f.flush()
                n += 1
                wins += row.get("won", False)
                if n % 25 == 0:
                    print(f"{n}/{len(seeds)} games, {wins} wins, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()
