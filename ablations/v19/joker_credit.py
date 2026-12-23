"""Hindsight credit for Jokers: did this Joker win the run? Measured by exact counterfactual replay.

usage: joker_credit.py OUT_DIR [--games 400] [--seed-start 4900000] [--antes 2,4,6,8] [--workers 15] [--check]

The teacher (V68) plays each game. Two kinds of counterfactual, each finished by the teacher from an
exact copy of the runner (the engine's RNG lives in the state and the teacher is deterministic, so the
main game is the factual side of every comparison):

  remove  At the first shop of each ante in --antes, every held Joker is deleted in turn (engine
          remove_joker: passives revert, no sell effects, no money). Measures the value of *holding*
          that Joker from here on, including whatever it has scaled to.
  unbuy   Whenever the teacher buys a Joker, the copy buys it, deletes it and refunds the price, then
          the teacher carries on shopping. Measures the value of the *purchase decision*.

Credit = factual outcome - counterfactual outcome (win, and antes reached). Writes OUT/credit.jsonl
(one row per counterfactual), OUT/games.jsonl, and OUT/obs/<seed>.pkl with the observation before
each purchase and after the buy / unbuy, for training a shop head on these labels.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")


def _finish(runner):
    from pylatro_agent.heuristic import HeuristicAgent
    agent = HeuristicAgent(shop_policy="search", grow_scalers=True)
    while not runner.done:
        mask = runner.compute_mask()
        runner.step(int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score)))
    return bool(runner.won), int(runner.max_ante)


def _describe(state, joker):
    extra = joker.extra
    try:
        json.dumps(extra)
    except TypeError:
        extra = repr(extra)[:200]
    return dict(key=joker.center_key, name=state.data.centers[joker.center_key]["name"],
                edition=next(iter(joker.edition), None) if joker.edition else None, extra=extra)


def play(task):
    seed, deck, antes, check, out_dir = task
    import torch
    from pylatro import load_game_data
    from pylatro.instances import remove_joker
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
    t = time.monotonic()
    runner = FastRunner(seed, data, win_ante=8, deck_key=deck, stake=1)
    agent = HeuristicAgent(shop_policy="search", grow_scalers=True)
    rows, obs, checked = [], [], None
    purchases: list[list] = []  # [center_key, ante bought, still unmatched]; object ids are not stable across steps
    seen_antes: set[int] = set()
    while not runner.done:
        mask = runner.compute_mask()
        action = int(agent.select_action(runner.state, runner.sub_phase, mask, round_score=runner.round_score))
        st = runner.state
        ante = int(st.round_resets.ante)
        if runner.sub_phase == SubPhase.SHOP:
            if ante in antes and ante not in seen_antes:
                seen_antes.add(ante)
                if check and checked is None:
                    checked = _finish(copy.deepcopy(runner, {id(data): data}))
                # Chaos control: the smallest perturbation we can make. If $1 flips outcomes as often as
                # deleting a Joker does, single-run credit is butterfly noise and only averages mean anything.
                nudge = copy.deepcopy(runner, {id(data): data})
                nudge.state.dollars += 1
                cf_won, cf_ante = _finish(nudge)
                rows.append(dict(kind="null_dollar", at_ante=ante, slot=None, purchase=None, bought_ante=None,
                                 n_jokers=len(st.jokers), dollars=int(st.dollars), cf_won=cf_won, cf_max_ante=cf_ante,
                                 key=None, name=None, edition=None, extra=None))
                used: set[int] = set()
                for slot, joker in enumerate(st.jokers):
                    hit = next((i for i, p in enumerate(purchases) if p[0] == joker.center_key and i not in used), None)
                    if hit is not None:
                        used.add(hit)
                    clone = copy.deepcopy(runner, {id(data): data})
                    remove_joker(clone.state, clone.state.jokers[slot])
                    cf_won, cf_ante = _finish(clone)
                    rows.append(dict(kind="remove", at_ante=ante, slot=slot, purchase=hit,
                                     bought_ante=purchases[hit][1] if hit is not None else None, n_jokers=len(st.jokers),
                                     dollars=int(st.dollars), cf_won=cf_won, cf_max_ante=cf_ante,
                                     **_describe(st, joker)))
            child = copy.deepcopy(runner, {id(data): data})
            child.step(action)
            if len(child.state.jokers) > len(st.jokers):
                # The teacher bought a Joker. Find it in the child by elimination against the parent's.
                parent_keys = [j.center_key for j in st.jokers]
                idx = next(i for i, j in enumerate(child.state.jokers)
                           if i >= len(parent_keys) or j.center_key != parent_keys[i])
                price = int(st.dollars) - int(child.state.dollars)
                desc = _describe(child.state, child.state.jokers[idx])
                unbuy = copy.deepcopy(child, {id(data): data})
                remove_joker(unbuy.state, unbuy.state.jokers[idx])
                unbuy.state.dollars += price
                ob_unbuy = None if unbuy.done else _build_obs(unbuy, tok)
                ob_buy = None if child.done else _build_obs(child, tok)
                cf_won, cf_ante = _finish(unbuy)
                rows.append(dict(kind="unbuy", at_ante=ante, slot=idx, purchase=len(purchases), bought_ante=ante,
                                 n_jokers=len(st.jokers), dollars=int(st.dollars), price=price,
                                 cf_won=cf_won, cf_max_ante=cf_ante, obs_index=len(obs), **desc))
                obs.append((_build_obs(runner, tok), action, ob_buy, ob_unbuy))
                purchases.append([desc["key"], ante])
        runner.step(action)
    won, max_ante = bool(runner.won), int(runner.max_ante)
    if checked is not None and checked != (won, max_ante):
        raise RuntimeError(f"seed {seed}: teacher replay {checked} != main game {(won, max_ante)}")
    final_keys = [j.center_key for j in runner.state.jokers]
    for r in rows:
        r.update(seed=seed, deck=deck, won=won, max_ante=max_ante, held_at_end=r["key"] in final_keys)
    with open(Path(out_dir) / "obs" / f"{seed}.pkl", "wb") as f:
        pickle.dump(obs, f, protocol=pickle.HIGHEST_PROTOCOL)
    return dict(seed=seed, deck=deck, won=won, max_ante=max_ante, sec=round(time.monotonic() - t, 1),
                final_jokers=[_describe(runner.state, j)["name"] for j in runner.state.jokers], rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed-start", type=int, default=4_900_000)
    ap.add_argument("--antes", default="2,4,6,8")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    antes = {int(x) for x in a.antes.split(",")}
    (a.out / "obs").mkdir(parents=True, exist_ok=True)
    games_path = a.out / "games.jsonl"
    done = {json.loads(line)["seed"] for line in games_path.open()} if games_path.exists() else set()
    tasks = [(s, DECKS[s % len(DECKS)], antes, a.check, str(a.out))
             for s in range(a.seed_start, a.seed_start + a.games) if s not in done]
    t0, n, nr = time.monotonic(), 0, 0
    pool = ProcessPoolExecutor(max_workers=a.workers)
    try:
        with games_path.open("a") as g, (a.out / "credit.jsonl").open("a") as cf:
            for fut in as_completed([pool.submit(play, t) for t in tasks]):
                try:
                    game = fut.result()
                except Exception as exc:  # one crash must not end the run
                    print(f"game failed: {exc!r}", flush=True)
                    continue
                for r in game.pop("rows"):
                    cf.write(json.dumps(r) + "\n")
                    nr += 1
                cf.flush()
                g.write(json.dumps(game) + "\n")
                g.flush()
                n += 1
                if n % 10 == 0:
                    print(f"{n}/{len(tasks)} games, {nr} counterfactuals, {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
