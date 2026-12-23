"""Generate V68 (search shop, grow_scalers) teacher games, one resumable Parquet file per game.

usage: gen.py OUT_DIR GAMES [--seed-start N] [--decks b_blue,b_red,...] [--workers 14]
Decks cycle by seed; each game is written as its own Parquet file for bounded-memory training.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pylatro_agent.transfer import CONFIRMATION_SEEDS, DEVELOPMENT_SEEDS

RESERVED = set(DEVELOPMENT_SEEDS) | set(CONFIRMATION_SEEDS) | set(range(10_000, 11_000))


def play(task):
    out, seed, deck = task
    import torch

    from pylatro import load_game_data
    from pylatro_agent.heuristic import HeuristicAgent
    from pylatro_agent.reward import DEFAULT_REWARD_CONFIG
    from pylatro_agent.tokenizer import Tokenizer
    from pylatro_agent.training.fast_generate import _run_game_single_pass
    from pylatro_agent.vocab import build_vocab

    torch.set_num_threads(1)
    global _CTX
    if "_CTX" not in globals():
        data = load_game_data()
        _CTX = (data, Tokenizer(vocab=build_vocab(data)))
    data, tok = _CTX
    t = time.monotonic()
    records, ante, won = _run_game_single_pass(
        seed, data, tok, HeuristicAgent(shop_policy="search", grow_scalers=True), 0.997,
        win_ante=8, reward_config=DEFAULT_REWARD_CONFIG, deck_key=deck, stake=1,
    )
    from pylatro_agent.training.model_generate import save_records

    # Partial files go outside the dataset dir so the loader's *.parquet glob never sees them.
    path = Path(out) / f"game_{seed}.parquet"
    tmp = Path(str(out) + "_tmp") / path.name
    tmp.parent.mkdir(exist_ok=True)
    save_records(records, tmp, reward_config=DEFAULT_REWARD_CONFIG)
    tmp.replace(path)
    return dict(seed=seed, deck=deck, records=len(records), won=bool(won), ante=int(ante),
                sec=round(time.monotonic() - t, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("games", type=int)
    ap.add_argument("--seed-start", type=int, default=2_000_000)
    ap.add_argument("--decks", default="b_blue", help="comma-separated, cycled by seed")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seeds, s = [], a.seed_start
    while len(seeds) < a.games:
        if s not in RESERVED:
            seeds.append(s)
        s += 1
    (a.out / "train_seeds.json").write_text(json.dumps({"seeds": seeds}))
    decks = a.decks.split(",")
    todo = [x for x in seeds if not (a.out / f"game_{x}.parquet").exists()]
    log = (a.out / "games.jsonl").open("a")
    done, wins, t0 = len(seeds) - len(todo), 0, time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(play, (str(a.out), x, decks[x % len(decks)])) for x in todo]
        for f in as_completed(futs):
            try:
                row = f.result()
            except Exception as exc:  # one teacher crash must not end the run; the seed simply has no file
                print(f"game failed: {exc!r}", flush=True)
                log.write(json.dumps({"failed": repr(exc)}) + "\n")
                continue
            log.write(json.dumps(row) + "\n")
            log.flush()
            done += 1
            wins += row["won"]
            if done % 25 == 0 or done == len(seeds):
                print(f"{done}/{len(seeds)} games, {wins} wins this session, "
                      f"{(time.monotonic() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
