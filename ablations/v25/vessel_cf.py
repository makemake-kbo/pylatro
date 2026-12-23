"""Would Steel or Glass cards win the Violet Vessel? A counterfactual on the policy's own games.

usage: vessel_cf.py CKPT LOSSES.jsonl OUT.jsonl [--reps 6] [--add 3] [--workers 6]

LOSSES.jsonl is loss_replay.py output for CKPT. For every game whose Ante-8 boss was the Vessel, replay it
greedily to its first Ante-8 shop (the boss is already revealed there), snapshot, and play the rest of the
game --reps times per variant with sampled actions (temperature 1, the same sampling seeds across variants):
  base   the deck as it was
  steel  --add random unenhanced cards turned to Steel
  glass  the same cards turned to Glass
  mult   the same cards turned to Mult (control: any enhancement)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

G = {}
VARIANTS = {"base": None, "steel": "m_steel", "glass": "m_glass", "mult": "m_mult"}


def _init(ckpt):
    torch.set_num_threads(1)
    from pylatro import load_game_data
    from pylatro_agent.reward import RewardConfig
    from pylatro_agent.vocab import build_vocab
    from pylatro_agent.watch import _load_model

    G["data"] = load_game_data()
    G["vocab"] = build_vocab(G["data"])
    G["model"], _ = _load_model(ckpt, G["vocab"], torch.device("cpu"))
    G["reward"] = RewardConfig(**torch.load(ckpt, map_location="cpu", weights_only=False)["reward_config"])


def _env(deck, seed):
    from pylatro_agent.env import BalatroEnv

    return BalatroEnv(seed=seed, stake=1, deck_key=deck, max_steps=2000, reward_config=G["reward"], data=G["data"],
                      vocab=G["vocab"], win_ante=8, enable_teacher=False)


def _act(obs, greedy):
    from pylatro_agent.training.ppo_observations import _single_obs_to_batch
    from pylatro_agent.training.ppo_policy import _grammar_distribution

    dist, _ = _grammar_distribution(G["model"], _single_obs_to_batch(obs, "cpu"), temperature=1.0)
    return int((dist.mode() if greedy else dist.sample()).item())


def _job(job):
    from pylatro_agent.env import SubPhase

    deck, seed, reps, add = job
    env = _env(deck, seed)
    obs, _ = env.reset(seed=seed)
    done = False
    with torch.inference_mode():
        while not done and not (env._sub_phase == SubPhase.SHOP and int(env.state.round_resets.ante) == 8):
            obs, _, term, trunc, _ = env.step(_act(obs, True))
            done = term or trunc
    if done or env.state.round_resets.blind_choices.get("Boss") != "bl_final_vessel":
        return dict(deck=deck, seed=seed, skipped=True)
    snap = env.snapshot()
    base_cards = [i for i, c in enumerate(env.state.deck_cards) if c.center_key == "c_base"]
    pick = random.Random(seed).sample(base_cards, min(add, len(base_cards)))
    out = {}
    for name, key in VARIANTS.items():
        wins = []
        for r in range(reps):
            e = _env(deck, seed)
            e.reset(seed=seed)
            e.restore_snapshot(snap)
            if key:
                for i in pick:
                    e.state.deck_cards[i].center_key = key
            e._prev_info = e._capture_state_info()
            o = e._obs_to_dict(e._build_obs(e._prev_info))
            torch.manual_seed(seed * 1000 + r)
            d, info = False, {}
            with torch.inference_mode():
                while not d:
                    o, _, term, trunc, info = e.step(_act(o, False))
                    d = term or trunc
            wins.append(bool(info.get("won", False)) and term)
        out[name] = wins
    return dict(deck=deck, seed=seed, skipped=False, converted=len(pick), wins=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("losses", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--add", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    games = [json.loads(x) for x in a.losses.open()]
    jobs = [(g["deck"], g["seed"], a.reps, a.add) for g in games
            if g["death"].get("ante") == 8 and g["death"].get("blind") == "Boss"
            and g["death"].get("boss") == "bl_final_vessel"]
    print(f"{len(jobs)} Vessel games", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.ckpt,)) as ex, a.out.open("w") as f:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs)):
            f.write(json.dumps(fut.result()) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
