"""Vessel counterfactual with build-fit picks: Glass/Mult on the cards the policy scores, Steel on the cards it holds.

usage: vessel_cf_fit.py CKPT LOSSES.jsonl OUT.jsonl [--reps 16] [--track 8] [--add 3] [--workers 6]

From each game's first Ante-8 shop, --track sampled rollouts (seeds disjoint from the evaluation seeds) count, per
deck card, how often it was scored and how often it was held during the Vessel round. The --add unenhanced cards
scored most become Glass (glass_fit) or Mult (mult_fit, control); the --add held most become Steel (steel_fit).
Then --reps paired rollouts per variant, as in vessel_cf.py.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from vessel_cf import _act, _env, _init  # noqa: E402


def _restore(deck, seed, snap):
    e = _env(deck, seed)
    e.reset(seed=seed)
    e.restore_snapshot(snap)
    e._prev_info = e._capture_state_info()
    return e


def _rollout(e, torch_seed, scored=None, held=None):
    """Sampled play to the end; optionally count deck-card indices scored / held in Ante-8 Boss hands."""
    if scored is not None:
        ctrl, orig = e._controller, e._controller.play_selected
        idx = {id(c): i for i, c in enumerate(e.state.deck_cards)}

        def play(indices):
            r = orig(indices)
            if int(e.state.round_resets.ante) == 8 and e.state.blind_on_deck == "Boss":
                scored.update(idx[id(c)] for c in r.score.scoring_cards if id(c) in idx)
                held.update(idx[id(c)] for c in r.score.held_cards if id(c) in idx)
            return r

        ctrl.play_selected = play
    o = e._obs_to_dict(e._build_obs(e._prev_info))
    torch.manual_seed(torch_seed)
    d, info, term = False, {}, False
    with torch.inference_mode():
        while not d:
            o, _, term, trunc, info = e.step(_act(o, False))
            d = term or trunc
    return bool(info.get("won", False)) and term


def _job(job):
    from pylatro_agent.env import SubPhase

    deck, seed, reps, track, add = job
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
    base = {i for i, c in enumerate(env.state.deck_cards) if c.center_key == "c_base"}
    scored, held = Counter(), Counter()
    for r in range(track):
        _rollout(_restore(deck, seed, snap), seed * 1000 + 500 + r, scored, held)
    rng = random.Random(seed)

    def top(cnt):
        ranked = sorted(base, key=lambda i: (-cnt[i], rng.random()))
        return ranked[:add]

    gpick, spick = top(scored), top(held)
    variants = {"base": ({}, []), "glass_fit": ("m_glass", gpick), "mult_fit": ("m_mult", gpick),
                "steel_fit": ("m_steel", spick)}
    out = {}
    for name, (key, pick) in variants.items():
        wins = []
        for r in range(reps):
            e = _restore(deck, seed, snap)
            for i in pick:
                e.state.deck_cards[i].center_key = key
            e._prev_info = e._capture_state_info()
            wins.append(_rollout(e, seed * 1000 + r))
        out[name] = wins
    return dict(deck=deck, seed=seed, skipped=False, gpick_scored=[scored[i] for i in gpick],
                spick_held=[held[i] for i in spick], wins=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("losses", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--track", type=int, default=8)
    ap.add_argument("--add", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    games = [json.loads(x) for x in a.losses.open()]
    jobs = [(g["deck"], g["seed"], a.reps, a.track, a.add) for g in games
            if g["death"].get("ante") == 8 and g["death"].get("blind") == "Boss"
            and g["death"].get("boss") == "bl_final_vessel"]
    if a.limit:
        jobs = jobs[:a.limit]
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
