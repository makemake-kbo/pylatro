"""Does the critic see the build? Remove one held Joker at a shop and compare the critic's win_prob shift
with the Monte Carlo shift (paired greedy rollouts with and without the Joker, resampled hidden state).

usage: critic_probe.py OUT --ckpt CKPT --refit CKPT2 [--games 60] [--worlds 8] [--mc-cases 300] [--workers 14]

Writes OUT/sens.jsonl (every removal: ante, joker, wp/wp_removed for both critics, a $-5 control) and
OUT/mc.jsonl (a random subset with MC outcomes).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")
G: dict = {}


def _init(ckpt, refit):
    torch.set_num_threads(1)
    from pylatro import load_game_data
    from pylatro_agent.reward import RewardConfig
    from pylatro_agent.vocab import build_vocab
    from pylatro_agent.watch import _load_model

    G["data"] = load_game_data()
    G["vocab"] = build_vocab(G["data"])
    G["model"], _ = _load_model(ckpt, G["vocab"], torch.device("cpu"))
    G["refit"], _ = _load_model(refit, G["vocab"], torch.device("cpu"))
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    G["reward"] = RewardConfig(**payload["reward_config"])


def _eval(obs):
    from pylatro_agent.training.ppo_observations import _single_obs_to_batch
    from pylatro_agent.training.ppo_policy import _grammar_distribution
    batch = _single_obs_to_batch(obs, "cpu")
    dist, v = _grammar_distribution(G["model"], batch, temperature=1.0)
    _, v2 = _grammar_distribution(G["refit"], batch, temperature=1.0)
    return int(dist.mode().item()), float(v["win_prob"][0]), float(v2["win_prob"][0])


def _obs(env):
    return env._obs_to_dict(env._build_obs())


def _env(seed):
    from pylatro_agent.env import BalatroEnv
    return BalatroEnv(seed=seed, stake=1, deck_key=DECKS[seed % len(DECKS)], max_steps=2000,
                      reward_config=G["reward"], data=G["data"], vocab=G["vocab"], win_ante=8, enable_teacher=False)


def _finish(env, obs):
    done, info = False, {}
    with torch.inference_mode():
        while not done:
            a, _, _ = _eval(obs)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
    return bool(info.get("won", False))


def _shop_states(seed):
    """Greedy game; at each shop entry, every single-Joker removal and a -$5 control."""
    from pylatro_agent.env import SubPhase
    from pylatro.instances import remove_joker
    from pylatro_agent.lookahead import clone_env
    env = _env(seed)
    obs, info = env.reset()
    rows, prev_phase, done, step = [], None, False, 0
    with torch.inference_mode():
        while not done:
            a, wp, wp2 = _eval(obs)
            phase = env._sub_phase
            if phase == SubPhase.SHOP and prev_phase not in (SubPhase.SHOP, SubPhase.BOOSTER_PACK) and env.state.jokers:
                ante = int(env.state.round_resets.ante)
                c = clone_env(env)
                c.state.dollars -= 5
                _, wpd, wpd2 = _eval(_obs(c))
                for j in range(len(env.state.jokers)):
                    c = clone_env(env)
                    key = c.state.jokers[j].center_key
                    remove_joker(c.state, c.state.jokers[j])
                    _, wpr, wpr2 = _eval(_obs(c))
                    rows.append(dict(seed=seed, step=step, ante=ante, joker=key, slot=j, n_jokers=len(env.state.jokers),
                                     wp=wp, wp_rm=wpr, wp2=wp2, wp2_rm=wpr2, wp_d5=wpd, wp2_d5=wpd2))
            prev_phase = phase
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            step += 1
    for r in rows:
        r["won"] = bool(info.get("won", False))
    return rows


def _mc(case, worlds):
    """Replay to the case's step, then paired resampled greedy rollouts with and without the Joker."""
    from pylatro.instances import remove_joker
    from pylatro_agent.lookahead import clone_env, resample_hidden
    env = _env(case["seed"])
    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(case["step"]):
            a, _, _ = _eval(obs)
            obs, *_ = env.step(a)
    assert env.state.jokers[case["slot"]].center_key == case["joker"]
    keep, rm = [], []
    for w in range(worlds):
        tag = f"probe{case['seed']}:{case['step']}:{w}"
        e = clone_env(env)
        resample_hidden(e, tag)
        keep.append(_finish(e, _obs(e)))
        e = clone_env(env)
        remove_joker(e.state, e.state.jokers[case["slot"]])
        resample_hidden(e, tag)
        rm.append(_finish(e, _obs(e)))
    return dict(case, mc_keep=float(np.mean(keep)), mc_rm=float(np.mean(rm)), worlds=worlds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--refit", required=True)
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--mc-cases", type=int, default=300)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sens = a.out / "sens.jsonl"
    seeds = [7_100_000 + i for i in range(a.games)]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.ckpt, a.refit)) as ex:
        if not sens.exists():
            rows = []
            for i, fut in enumerate(as_completed([ex.submit(_shop_states, s) for s in seeds])):
                rows += fut.result()
                print(f"sens {i + 1}/{len(seeds)} games, {len(rows)} removals", flush=True)
            sens.write_text("".join(json.dumps(r) + "\n" for r in rows))
        rows = [json.loads(x) for x in sens.open()]
        rng = random.Random(0)
        cases = rng.sample(rows, min(a.mc_cases, len(rows)))
        mc = a.out / "mc.jsonl"
        done = {(r["seed"], r["step"], r["slot"]) for r in map(json.loads, mc.open())} if mc.exists() else set()
        cases = [c for c in cases if (c["seed"], c["step"], c["slot"]) not in done]
        with mc.open("a") as f:
            for i, fut in enumerate(as_completed([ex.submit(_mc, c, a.worlds) for c in cases])):
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
                if (i + 1) % 20 == 0:
                    print(f"mc {i + 1}/{len(cases)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
