"""PPO from v20_L with a KL anchor to the starting policy, on all 15 decks, win-only reward.

usage: ppo_run.py OUT_DIR [--updates 400] [--envs 30] [--rollout 256] [--ref-kl 0.05] [--lr 3e-6]
                  [--warmup 10] [--device mps] [--resume CKPT]

The actor transfers from v20_L; the critic starts fresh (win-only objective) and trains alone for
--warmup updates. Environment i plays deck DECKS[i % 15]. The development and confirmation panels
are excluded from training seeds; checkpoints are judged by tools/evaluate_checkpoint.py on the
six-deck development panel, not by the in-loop evaluation (which is effectively off).
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v21"))

V20_L = "ablations/pilot_v68/arms/v20_L/checkpoints/supervised_epoch5.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--updates", type=int, default=400)
    ap.add_argument("--envs", type=int, default=30)
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--micro", type=int, default=128)
    ap.add_argument("--ref-kl", type=float, default=0.05)
    ap.add_argument("--entropy", type=float, default=0.003)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--danger-temp", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--init", default=V20_L)
    ap.add_argument("--resume")
    ap.add_argument("--seed", type=int, default=2211)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    multiprocessing.set_start_method("spawn", force=True)

    from rollout_eval import DECKS

    from pylatro_agent.agent import AgentConfig
    from pylatro_agent.checkpoint import load_checkpoint_payload
    from pylatro_agent.reward import RewardConfig
    from pylatro_agent.training.ppo import train_ppo
    from pylatro_agent.training.ppo_config import PPOConfig
    from pylatro_agent.transfer import CONFIRMATION_SEEDS, DEVELOPMENT_SEEDS

    agent = AgentConfig(**load_checkpoint_payload(a.init, "cpu")["agent_config"])
    cfg = PPOConfig(
        seed=a.seed, device=a.device, precision="fp32",
        deck_key=",".join(DECKS), num_envs=a.envs, rollout_length=a.rollout,
        total_updates=a.updates, total_timesteps=a.updates * a.envs * a.rollout,
        mini_batch_size=a.batch, micro_batch_size=a.micro, ppo_epochs=4, lr=a.lr,
        win_ante=8, reward_config=RewardConfig(objective="milestone"),
        hand_ar_mixture_eps=agent.hand_ar_mixture_eps,
        entropy_coeff=a.entropy, ref_kl_coeff=a.ref_kl, ref_checkpoint=a.init, critic_warmup_updates=a.warmup,
        return_path_coeff=0.0, rollout_temperature=a.temp, danger_rollout_temperature=a.danger_temp,
        eval_before_training=False, eval_interval=10**6, eval_games=8, eval_sampled_games=0,
        checkpoint_interval=a.ckpt_every, log_interval=1,
        training_excluded_seeds=list(DEVELOPMENT_SEEDS) + list(CONFIRMATION_SEEDS),
        save_dir=str(a.out / "checkpoints"), log_dir=str(a.out / "events"),
        stop_request_path=str(a.out / "stop_request.json"),
    )
    if a.resume:
        train_ppo(cfg, agent_config=agent, resume_path=a.resume)
    else:
        train_ppo(cfg, agent_config=agent, actor_transfer_path=a.init)


if __name__ == "__main__":
    main()
