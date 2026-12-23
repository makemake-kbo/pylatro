"""Train one supervised arm on the pilot V68 games.

usage: train_arm.py NAME [--head legacy_v1] [--eps 0.5] [--epochs 5] [--games-dir games]
"""
import argparse
import json
import logging
import pickle
from pathlib import Path

from pylatro_agent.agent import AgentConfig
from pylatro_agent.reward import DEFAULT_REWARD_CONFIG
from pylatro_agent.training.model_generate import load_records
from pylatro_agent.training.supervised import SupervisedConfig, train_supervised
from pylatro_agent.transfer import CONFIRMATION_SEEDS, DEVELOPMENT_SEEDS

HERE = Path(__file__).parent
RESERVED = tuple(sorted(set(DEVELOPMENT_SEEDS) | set(CONFIRMATION_SEEDS) | set(range(10_000, 11_000))))


def load_games(games_dir):
    """Load every game in the manifest; Parquet datasets are read eagerly (diagnostic-sized sets only)."""
    seeds = json.loads((games_dir / "train_seeds.json").read_text())["seeds"]
    records = []
    for seed in seeds:
        path = games_dir / f"game_{seed}.pkl"
        if path.exists():
            with path.open("rb") as f:
                records.extend(pickle.load(f))
        elif (path := path.with_suffix(".parquet")).exists():
            records.extend(load_records(path, reward_config=DEFAULT_REWARD_CONFIG))
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--head", default="legacy_v1")
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--games-dir", type=Path, default=HERE / "games")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--outcome-weight-beta", type=float, default=1.5)
    ap.add_argument("--precision", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--num-workers", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parquet = any(a.games_dir.glob("*.parquet"))
    records = None if parquet else load_games(a.games_dir)
    if records is not None:
        logging.info("Loaded %d records from %d games", len(records), len({r["seed"] for r in records}))
    out = HERE / "arms" / a.name
    train_supervised(
        SupervisedConfig(
            max_epochs=a.epochs,
            device=a.device,
            hand_ar_mixture_eps=a.eps,
            reward_config=DEFAULT_REWARD_CONFIG,
            excluded_seeds=RESERVED,
            outcome_weight_beta=a.outcome_weight_beta,
            deck_key="b_blue",
            save_dir=str(out / "checkpoints"),
            log_dir=str(out / "runs"),
            log_interval=50,
            data_path=str(a.games_dir) if parquet else None,
            num_workers=a.num_workers,
        ),
        agent_config=AgentConfig(action_head_variant=a.head, hand_ar_mixture_eps=a.eps, precision=a.precision),
        records=records,
    )


if __name__ == "__main__":
    main()
