"""Where are games lost? Replay a checkpoint's greedy development-panel games and record the death and
the build along the way.

usage: loss_replay.py CKPT EVAL_DIR OUT.jsonl [--workers 10]

EVAL_DIR is the eval_ckpt.sh output for CKPT (its outcomes.jsonl verify that the replay reproduces the
panel game). Per game: deck, won, death ante/blind/boss, blind target and score reached, hands/discards
left, and at every shop entry the ante, money, Jokers, Joker slots, hand levels, deck size; plus counts
of each action type per ante.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

DECKS6 = ("b_blue", "b_red", "b_black", "b_green", "b_painted", "b_checkered")
G = {}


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


def _snapshot(s):
    levels = {k: v["level"] for k, v in s.hands.items() if v["level"] > 1}
    played = Counter({k: v["played"] for k, v in s.hands.items() if v["played"]})
    return dict(ante=int(s.round_resets.ante), dollars=int(s.dollars),
                jokers=[j.center_key for j in s.jokers],
                levels=levels, top_hand=played.most_common(1)[0][0] if played else None,
                deck_size=len(s.deck_cards) if hasattr(s, "deck_cards") else None,
                vouchers=list(s.used_vouchers) if hasattr(s, "used_vouchers") else [],
                enh=dict(Counter(c.center_key for c in s.deck_cards if c.center_key != "c_base")),
                used={k: int(v["count"]) for k, v in s.consumeable_usage.items()})


def _replay(job):
    from pylatro_agent.env import BalatroEnv, SubPhase
    from pylatro_agent.training.ppo_metrics import _action_type_name
    from pylatro_agent.training.ppo_observations import _single_obs_to_batch
    from pylatro_agent.action import ActionType, decode_action
    from pylatro_agent.subset_actions import subset_indices
    from pylatro_agent.training.ppo_policy import _grammar_distribution

    deck, seed = job
    env = BalatroEnv(seed=seed, stake=1, deck_key=deck, max_steps=2000, reward_config=G["reward"],
                     data=G["data"], vocab=G["vocab"], win_ante=8, enable_teacher=False)
    obs, info = env.reset()
    shops, actions, prev_phase, done = [], Counter(), None, False
    plays = Counter()  # per Ante: hands played, Steel held / played, Glass played, in-hand Steel and Glass
    last = {}
    with torch.inference_mode():
        while not done:
            phase = env._sub_phase
            s = env.state
            if phase == SubPhase.SHOP and prev_phase not in (SubPhase.SHOP, SubPhase.BOOSTER_PACK):
                shops.append(_snapshot(s))
            if phase not in (SubPhase.SHOP, SubPhase.BOOSTER_PACK):
                c = env._controller
                last = dict(ante=int(s.round_resets.ante), blind=str(s.blind_on_deck),
                            boss=s.round_resets.blind_choices.get("Boss"),
                            target=float(c.blind_target() or 0), score=float(c.round_score or 0),
                            hands_left=int(s.current_round.hands_left),
                            discards_left=int(s.current_round.discards_left))
            dist, _ = _grammar_distribution(G["model"], _single_obs_to_batch(obs, "cpu"), temperature=1.0)
            a = int(dist.mode().item())
            actions[f"{int(s.round_resets.ante)}:{_action_type_name(a)}"] += 1
            dec = decode_action(a)
            if dec.action_type == ActionType.PLAY_SUBSET:
                idx = set(subset_indices(dec.index))
                an = int(s.round_resets.ante)
                hand = s.hand_cards
                plays[f"{an}:plays"] += 1
                plays[f"{an}:steel_in_hand"] += sum(c.center_key == "m_steel" for c in hand)
                plays[f"{an}:steel_played"] += sum(c.center_key == "m_steel" for i, c in enumerate(hand) if i in idx)
                plays[f"{an}:glass_in_hand"] += sum(c.center_key == "m_glass" for c in hand)
                plays[f"{an}:glass_played"] += sum(c.center_key == "m_glass" for i, c in enumerate(hand) if i in idx)
            prev_phase = phase
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
    s = env.state
    last["final_score"] = float(env._controller.round_score or 0)
    return dict(deck=deck, seed=seed, won=bool(info.get("won", False)), stalled=bool(trunc and not term),
                max_ante=int(s.round_resets.ante), death=last, final=_snapshot(s), shops=shops,
                actions=dict(actions), plays=dict(plays))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    ref = {}
    for d in DECKS6:
        for r in map(json.loads, open(a.eval_dir / f"{d}_greedy/outcomes.jsonl")):
            ref[(d, r["seed"])] = r
    mism = 0
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.ckpt,)) as ex, a.out.open("w") as f:
        futs = [ex.submit(_replay, k) for k in ref]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            r["matches_panel"] = r["won"] == ref[(r["deck"], r["seed"])]["won"]
            mism += not r["matches_panel"]
            f.write(json.dumps(r) + "\n")
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(futs)} replayed, {mism} differ from the panel", flush=True)
    print(f"done; {mism} of {len(ref)} replays differ from the panel outcome")


if __name__ == "__main__":
    sys.exit(main())
