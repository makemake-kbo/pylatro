"""Play the development panel with model look-ahead on hand decisions (or greedily, as the paired control).

usage: lookahead_eval.py CHECKPOINT OUT_DIR [--search] [--decks b_blue,...] [--games 200] [--workers 12]
                         [--worlds 16] [--candidates 4] [--confident 0.9] [--margin-se 2.0]
       lookahead_eval.py --compare OUT_A OUT_B

Each worker runs one game at a time on the CPU. Outcomes go to OUT/<deck>.jsonl and search
records to OUT/<deck>.searches.jsonl; reruns skip finished seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

DECKS = "b_blue,b_red,b_black,b_green,b_painted,b_checkered"
_CTX = None


def _init(checkpoint, config, search_device):
    global _CTX
    import torch

    from pylatro import load_game_data
    from pylatro_agent.lookahead import Lookahead, LookaheadConfig
    from pylatro_agent.transfer import load_policy
    from pylatro_agent.vocab import build_vocab

    torch.set_num_threads(1)
    data = load_game_data()
    vocab = build_vocab(data)
    cpu = torch.device("cpu")
    model, _reward, _payload = load_policy(checkpoint, vocab, cpu)
    search_model = None
    if search_device != "cpu":
        search_model, _reward, _payload = load_policy(checkpoint, vocab, torch.device(search_device))
    _CTX = (data, vocab, Lookahead(model, cpu, LookaheadConfig(**config), search_model=search_model,
                                   search_device=torch.device(search_device)))


def play(seed, deck, search):
    from pylatro_agent.env import BalatroEnv
    from pylatro_agent.reward import RewardConfig

    data, vocab, look = _CTX
    env = BalatroEnv(seed=seed, data=data, vocab=vocab, enable_teacher=False, deck_key=deck, stake=1,
                     win_ante=8, max_steps=256, reward_config=RewardConfig(objective="milestone"))
    started = time.monotonic()
    obs, _ = env.reset(seed=seed)
    steps = searched = switched = 0
    records = []
    try:
        while True:
            if search:
                action, record = look.act(env, obs, f"{seed}/{steps}")
                if record is not None:
                    searched += 1
                    switched += record.chosen != record.greedy
                    records.append({"seed": seed, "step": steps, "ante": env.state.round_resets.ante,
                                    **asdict(record)})
            else:
                dist, _ = look.evaluate([obs])
                action = int(dist.mode()[0])
            obs, _r, terminated, truncated, info = env.step(action)
            steps += 1
            if terminated or truncated:
                return {
                    "seed": seed, "deck": deck, "won": bool(info["won"]), "final_ante": int(info["ante"]),
                    "steps": steps, "searched": searched, "switched": switched, "censored": bool(truncated),
                    "seconds": round(time.monotonic() - started, 1),
                }, records
    finally:
        env.close()


def run(args):
    from pylatro_agent.transfer import DEVELOPMENT_SEEDS

    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(worlds=args.worlds, candidates=args.candidates, confident=args.confident, margin_se=args.margin_se)
    (args.out / "config.json").write_text(json.dumps({**config, "checkpoint": str(args.checkpoint),
                                                      "search": args.search}, indent=2))
    seeds = DEVELOPMENT_SEEDS[: args.games]
    tasks = []
    for deck in args.decks.split(","):
        path = args.out / f"{deck}.jsonl"
        done = {json.loads(line)["seed"] for line in path.open()} if path.exists() else set()
        tasks += [(s, deck) for s in seeds if s not in done]
    t0, n, wins = time.monotonic(), 0, 0
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(str(args.checkpoint), config, args.search_device)) as pool:
        futures = {pool.submit(play, s, d, args.search): (s, d) for s, d in tasks}
        for future in as_completed(futures):
            row, records = future.result()
            with (args.out / f"{row['deck']}.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if records:
                with (args.out / f"{row['deck']}.searches.jsonl").open("a") as f:
                    f.writelines(json.dumps(r) + "\n" for r in records)
            n += 1
            wins += row["won"]
            print(f"{n}/{len(tasks)} games, {wins} wins, {(time.monotonic() - t0) / 60:.1f} min "
                  f"({row['deck']} {row['seed']}: won={row['won']} searched={row['searched']} "
                  f"switched={row['switched']} {row['seconds']}s)", flush=True)


def compare(a: Path, b: Path):
    total_a = total_b = a_only = b_only = 0
    for path in sorted(a.glob("b_*.jsonl")):
        if path.name.endswith(".searches.jsonl") or not (b / path.name).exists():
            continue
        load = lambda p: {r["seed"]: r["won"] for r in map(json.loads, p.open())}
        ra, rb = load(path), load(b / path.name)
        seeds = sorted(set(ra) & set(rb))
        wa, wb = sum(ra[s] for s in seeds), sum(rb[s] for s in seeds)
        ao, bo = sum(ra[s] and not rb[s] for s in seeds), sum(rb[s] and not ra[s] for s in seeds)
        total_a, total_b, a_only, b_only = total_a + wa, total_b + wb, a_only + ao, b_only + bo
        print(f"{path.stem:12s} {wa:4d} vs {wb:4d}  ({len(seeds)} seeds; +{ao} / -{bo})")
    z = (a_only - b_only) / math.sqrt(a_only + b_only) if a_only + b_only else 0.0
    print(f"{'total':12s} {total_a:4d} vs {total_b:4d}  paired z {z:+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path, nargs="?")
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--search-device", default="mps", help="device for the batched search play-outs")
    ap.add_argument("--decks", default=DECKS)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--confident", type=float, default=0.9)
    ap.add_argument("--margin-se", type=float, default=2.0)
    ap.add_argument("--compare", nargs=2, type=Path)
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    run(args)


if __name__ == "__main__":
    main()
