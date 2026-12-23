"""Expert-iteration step: fine-tune a checkpoint toward rollout-best shop candidates, anchored by teacher BC.

usage: exit_train.py CHECKPOINT LABEL_DIR [LABEL_DIR ...] --out OUT_DIR [--games-dir ablations/v20/games_abcd]
                     [--steps 3000] [--lr 2e-5] [--label-coef 1.0] [--tau 0.05] [--shrink 16] [--device mps]

Each labelled shop decision has candidates c with paired rollout wins; the teacher's action is c=0.
Advantage of c: mean(wins[c] - wins[0]) over its rollouts, shrunk by n / (n + shrink) so an
8-rollout estimate counts for a third of a 40-rollout one. Target: softmax(adv / tau) over the
candidates; loss: cross-entropy of the policy's log-probabilities on those candidates (renormalised
over the candidate set, so only their relative order is trained). Every step also takes a teacher BC
batch with the full supervised loss, which keeps the rest of the policy and the critic where they were.

10% of decisions (by seed) are held out. The report metric is the expected advantage of the policy's
choice among the candidates, sum_c pi(c | candidates) * adv_c, which is 0 for "always the teacher" and
rises only if the policy generalises to which alternatives win.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from pylatro import load_game_data
from pylatro_agent.agent import AgentConfig, BalatroAgent
from pylatro_agent.checkpoint import load_checkpoint_payload, save_checkpoint
from pylatro_agent.reward import DEFAULT_REWARD_CONFIG
from pylatro_agent.shop_gain_targets import shop_gain_loss
from pylatro_agent.training.model_generate import load_records
from pylatro_agent.training.ppo_policy import _grammar_distribution
from pylatro_agent.training.supervised import SupervisedConfig, _collate_batch
from pylatro_agent.value_head import outcome_nll, return_huber_loss
from pylatro_agent.vocab import build_vocab

log = logging.getLogger("exit")


def load_labels(dirs, tau, shrink):
    out = []
    for d in map(Path, dirs):
        by_seed = {}
        for line in (d / "labels.jsonl").open():
            row = json.loads(line)
            by_seed.setdefault(row["seed"], {})[row["shop_idx"]] = row
        for seed, rows in by_seed.items():
            pkl = d / "obs" / f"{seed}.pkl"
            if not pkl.exists():
                continue
            for obs, _mask, cands, shop_idx in pickle.load(pkl.open("rb")):
                row = rows.get(shop_idx)
                if row is None or row["cands"] != list(cands):
                    continue
                t = np.array(row["wins"][0], dtype=np.float32)
                adv = []
                for w in row["wins"]:
                    w = np.array(w, dtype=np.float32)
                    n = len(w)
                    adv.append(float((w - t[:n]).mean()) * n / (n + shrink))
                adv = np.array(adv, dtype=np.float32)
                p = np.exp((adv - adv.max()) / tau)
                out.append(dict(seed=seed, obs=obs, cands=list(cands), adv=adv, target=p / p.sum(),
                                record=dict(obs=obs, action=int(cands[0]), return_target=0.0,
                                            terminal_outcome_mask=0.0, won=bool(row["game_won"]), max_ante=8)))
    return out


def candidate_logp(model, rows, device, cfg):
    """log pi(c | candidate set) for each row; returns a padded [B, K] tensor and its validity mask."""
    batch = _collate_batch([r["record"] for r in rows], device, cfg)
    dist, _ = _grammar_distribution(model, batch)
    k = max(len(r["cands"]) for r in rows)
    logp = torch.full((len(rows), k), -1e9, device=device)
    valid = torch.zeros((len(rows), k), dtype=torch.bool, device=device)
    for j in range(k):
        acts = torch.tensor([r["cands"][j] if j < len(r["cands"]) else r["cands"][0] for r in rows], device=device)
        has = torch.tensor([j < len(r["cands"]) for r in rows], device=device)
        lp = dist.log_prob(acts)
        logp[:, j] = torch.where(has, lp, logp[:, j])
        valid[:, j] = has
    return torch.log_softmax(logp, dim=1), valid


def pad(rows, key, k, device):
    return torch.tensor(np.array([np.pad(r[key], (0, k - len(r[key]))) for r in rows]), dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model, rows, device, cfg, bs=64):
    model.eval()
    ea, top_adv, agree = [], [], []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        lp, valid = candidate_logp(model, chunk, device, cfg)
        pi = lp.exp() * valid
        k = lp.shape[1]
        adv = pad(chunk, "adv", k, device)
        ea.append((pi * adv).sum(1))
        top_adv.append(adv.gather(1, pi.argmax(1, keepdim=True)).squeeze(1))
        agree.append((pi.argmax(1) == 0).float())
    model.train()
    cat = lambda xs: torch.cat(xs).mean().item()  # noqa: E731
    best = float(np.mean([r["adv"].max() for r in rows]))
    return dict(exp_adv=cat(ea), argmax_adv=cat(top_adv), teacher_top=cat(agree), oracle=best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--games-dir", type=Path, default=Path("ablations/v20/games_abcd"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bc-batch", type=int, default=128)
    ap.add_argument("--label-batch", type=int, default=32)
    ap.add_argument("--label-coef", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--shrink", type=float, default=16.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)

    payload = load_checkpoint_payload(a.checkpoint, "cpu")
    agent_config = AgentConfig(**payload["agent_config"])
    model = BalatroAgent(agent_config, build_vocab(load_game_data())).to(device)
    model.load_state_dict(payload["state_dict"])
    model.train()
    cfg = SupervisedConfig(device=a.device)
    reward_config = replace(DEFAULT_REWARD_CONFIG, gamma=cfg.gamma, potential_win_ante=cfg.win_ante)
    bc = load_records(a.games_dir, reward_config=reward_config)
    labels = load_labels(a.labels, a.tau, a.shrink)
    seeds = sorted({r["seed"] for r in labels})
    held = set(random.Random(1).sample(seeds, max(1, len(seeds) // 10)))
    train = [r for r in labels if r["seed"] not in held]
    val = [r for r in labels if r["seed"] in held]
    log.info("BC records %d; label decisions %d train / %d held out", len(bc), len(train), len(val))
    a.out.mkdir(parents=True, exist_ok=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    history = [dict(step=0, **evaluate(model, val, device, cfg))]
    log.info("step 0 held-out %s", history[-1])
    for step in range(1, a.steps + 1):
        idx = np.random.randint(len(bc), size=a.bc_batch)
        batch = _collate_batch([bc[int(i)] for i in idx], device, cfg)
        dist, vd = _grammar_distribution(model, batch)
        w = batch["bc_weight"]
        bc_loss = -(dist.log_prob(batch["actions"]) * w).sum() / w.sum()
        critic = (cfg.value_loss_coeff * return_huber_loss(vd, batch["value_target"])
                  + cfg.outcome_loss_coeff * outcome_nll(vd["outcome_probabilities"], batch["terminal_outcome_target"],
                                                         batch["terminal_outcome_mask"]))
        gain = shop_gain_loss(vd["shop_gain_prediction"], batch["shop_gain_targets"], batch["shop_gain_mask"],
                              batch["token_types"])
        rows = random.sample(train, min(a.label_batch, len(train)))
        lp, valid = candidate_logp(model, rows, device, cfg)
        target = pad(rows, "target", lp.shape[1], device)
        label_loss = -(target * lp.masked_fill(~valid, 0.0)).sum(1).mean()
        loss = bc_loss + critic + cfg.shop_gain_loss_coeff * gain + a.label_coef * label_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "mps" and step % 50 == 0:
            torch.mps.empty_cache()
        if step % a.eval_every == 0 or step == a.steps:
            history.append(dict(step=step, bc_loss=bc_loss.item(), label_loss=label_loss.item(),
                                **evaluate(model, val, device, cfg)))
            log.info("step %d %s", step, history[-1])
            (a.out / "history.json").write_text(json.dumps(history, indent=1))
    save_checkpoint(model, a.out / "checkpoint.pt", extra={
        k: v for k, v in payload.items() if k not in ("state_dict", "tokenizer_version", "tokenizer_semantics")
    } | {"exit_args": {k: str(v) for k, v in vars(a).items()}, "agent_config": asdict(model.config)})
    log.info("saved %s", a.out / "checkpoint.pt")


if __name__ == "__main__":
    main()
