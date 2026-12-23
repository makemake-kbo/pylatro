"""Gate check: score the v23 Joker-removal Monte Carlo cases with a v24 critic checkpoint.

usage: probe_critic.py V24_CKPT [--mc ablations/v23/probe/mc.jsonl] [--workers 6]

Each case is replayed greedily with the v24 checkpoint's policy (identical to u550 during warm-up, which
generated the cases), then the v24 critic scores the state with and without the Joker. Reports the
correlation with the Monte Carlo credit next to the old critics' (stored in the case file).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")
G = {}


def _init(ckpt):
    torch.set_num_threads(1)
    from v24lib import AttnCritic

    from pylatro import load_game_data
    from pylatro_agent.reward import RewardConfig
    from pylatro_agent.vocab import build_vocab
    from pylatro_agent.watch import _load_model

    G["data"] = load_game_data()
    G["vocab"] = build_vocab(G["data"])
    G["model"], _ = _load_model(ckpt, G["vocab"], torch.device("cpu"))
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    G["critic"] = AttnCritic(G["model"].config.d_model)
    G["critic"].load_state_dict(payload["v24"]["critic"])
    G["critic"].eval()
    G["reward"] = RewardConfig(**payload["reward_config"])


def _score(case):
    from v24lib import clone_env, forward

    from pylatro.instances import remove_joker
    from pylatro_agent.env import BalatroEnv
    from pylatro_agent.training.ppo_observations import _single_obs_to_batch

    env = BalatroEnv(seed=case["seed"], stake=1, deck_key=DECKS[case["seed"] % 15], max_steps=2000,
                     reward_config=G["reward"], data=G["data"], vocab=G["vocab"], win_ante=8, enable_teacher=False)
    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(case["step"]):
            dist, _, _ = forward(G["model"], None, _single_obs_to_batch(obs, "cpu"))
            obs, *_ = env.step(int(dist.mode().item()))
        if env.state.jokers[case["slot"]].center_key != case["joker"]:
            return None
        _, v, _ = forward(G["model"], G["critic"], _single_obs_to_batch(obs, "cpu"), policy=False)
        c = clone_env(env)
        remove_joker(c.state, c.state.jokers[case["slot"]])
        _, v2, _ = forward(G["model"], G["critic"], _single_obs_to_batch(c._obs_to_dict(c._build_obs()), "cpu"),
                           policy=False)
    return dict(case, wp3=float(v["win_prob"][0]), wp3_rm=float(v2["win_prob"][0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--mc", default="ablations/v23/probe/mc.jsonl")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cases = [json.loads(x) for x in open(a.mc)]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.ckpt,)) as ex:
        rows = [r for r in ex.map(_score, cases) if r is not None]
    mc = np.array([r["mc_keep"] - r["mc_rm"] for r in rows])
    print(f"{len(rows)}/{len(cases)} cases replayed; Monte Carlo credit {mc.mean():+.3f}; noise ceiling r≈0.63")
    for tag, k1, k2 in (("PPO u550 critic", "wp", "wp_rm"), ("refit v23", "wp2", "wp2_rm"), ("v24", "wp3", "wp3_rm")):
        c = np.array([r[k1] - r[k2] for r in rows])
        line = f"{tag:16s} mean {c.mean():+.3f}  r {np.corrcoef(c, mc)[0, 1]:+.3f}"
        for lo, hi in ((1, 3), (4, 5), (6, 8)):
            s = np.array([lo <= r["ante"] <= hi for r in rows])
            line += f"  | ante {lo}-{hi} r {np.corrcoef(c[s], mc[s])[0, 1]:+.3f}"
        print(line)
    keep = np.array([r["mc_keep"] for r in rows])
    for tag, k in (("PPO u550", "wp"), ("refit v23", "wp2"), ("v24", "wp3")):
        p = np.array([r[k] for r in rows])
        print(f"level {tag:10s} mean pred {p.mean():.3f} vs Monte Carlo keep {keep.mean():.3f}")


if __name__ == "__main__":
    main()
