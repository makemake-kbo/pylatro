"""Bootstrapped critic ensemble on a frozen policy trunk: P(win) with a confidence.

usage:
  critic_ensemble.py train CHECKPOINT GAMES_DIR OUT.pt [--members 5] [--layers 2] [--epochs 1] [--device cuda]
  critic_ensemble.py eval  CHECKPOINT OUT.pt HELDOUT_DIR [--device cuda]

The trunk's first n_layers - L layers stay frozen and run once per batch. Each member owns a copy of
the last L layers, the final norm and a freshly initialised value head. Members are bootstrapped by
game: every game gets an independent Poisson(1) weight per member, so each sees its own resample of
whole games. Their disagreement is the confidence signal: score actions by mean - k * std.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

log = logging.getLogger("critic_ensemble")


class CriticEnsemble(nn.Module):
    def __init__(self, base: nn.Module, members: int, layers: int, seed: int = 0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.split = len(base.backbone.layers) - layers
        self.members = nn.ModuleList()
        for m in range(members):
            torch.manual_seed(seed + 1000 * m)
            head = copy.deepcopy(base.value_head)
            for module in head.modules():
                if isinstance(module, nn.Linear):
                    module.reset_parameters()
            self.members.append(nn.ModuleDict({
                "layers": copy.deepcopy(base.backbone.layers[self.split:]),
                "norm": copy.deepcopy(base.backbone.final_norm),
                "head": head,
            }))
        for p in self.members.parameters():
            p.requires_grad_(True)

    def prefix(self, batch):
        from pylatro_agent.constants import HISTORY_ROUNDS, HISTORY_START
        from pylatro_agent.precision import backbone_autocast

        b = self.base
        attention_mask = batch["attention_mask"]
        if batch.get("history_round_mask") is not None:
            attention_mask = attention_mask.clone()
            attention_mask[:, HISTORY_START: HISTORY_START + HISTORY_ROUNDS] = batch["history_round_mask"]
        with torch.no_grad():
            x = b.embedding(
                batch["tokens"], batch["token_types"], batch["scalars"],
                batch.get("history_events"), batch.get("history_event_features"), batch.get("history_cards"),
                batch.get("history_card_mask"), batch.get("history_jokers"), batch.get("history_joker_mask"),
                batch.get("history_event_mask"), batch.get("history_omitted"),
            )
            padding = attention_mask == 0
            with backbone_autocast(b.config.precision, x.device):
                for layer in b.backbone.layers[: self.split]:
                    x = layer(x, key_padding_mask=padding)
        return x, attention_mask, padding

    def forward(self, batch):
        """Per-member outcome probabilities, shape (members, batch, classes)."""
        from pylatro_agent.constants import CURRENT_ANTE_SCALAR_INDEX, WIN_ANTE_SCALAR_INDEX
        from pylatro_agent.precision import backbone_autocast

        x0, attention_mask, padding = self.prefix(batch)
        scalars = batch["scalars"]
        out = []
        for member in self.members:
            x = x0
            with backbone_autocast(self.base.config.precision, x.device):
                for layer in member["layers"]:
                    x = layer(x, key_padding_mask=padding)
                x = member["norm"](x)
            with torch.autocast(device_type=x.device.type, enabled=False):
                value = member["head"](x.float(), attention_mask,
                                       current_antes=scalars[:, CURRENT_ANTE_SCALAR_INDEX],
                                       win_antes=scalars[:, WIN_ANTE_SCALAR_INDEX])
            out.append(value["outcome_probabilities"])
        return torch.stack(out)


def _poisson_weights(seeds, members):
    """Game-level bootstrap: a deterministic Poisson(1) weight per (game, member)."""
    rows = []
    for s in seeds:
        h = int(hashlib.sha256(str(int(s)).encode()).hexdigest()[:12], 16)
        rows.append(np.random.default_rng(h).poisson(1.0, size=members))
    return np.asarray(rows, dtype=np.float32)


def _base(checkpoint, device, precision):
    from pylatro import load_game_data
    from pylatro_agent.transfer import load_policy
    from pylatro_agent.vocab import build_vocab

    model, _, _ = load_policy(checkpoint, build_vocab(load_game_data()), device)
    model.config.precision = precision
    return model


def load_ensemble(checkpoint, path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    ens = CriticEnsemble(_base(checkpoint, device, payload.get("precision", "fp32")),
                         payload["members"], payload["layers"])
    ens.members.load_state_dict(payload["state_dict"])
    return ens.to(device).eval()


def _batches(records, indices, batch_size, device):
    from pylatro_agent.reward import DEFAULT_REWARD_CONFIG
    from pylatro_agent.training.supervised import SupervisedConfig, _collate_batch

    cfg = SupervisedConfig(reward_config=DEFAULT_REWARD_CONFIG)
    for start in range(0, len(indices), batch_size):
        recs = [records[int(i)] for i in indices[start:start + batch_size]]
        yield recs, _collate_batch(recs, device, config=cfg)


def train(a):
    from pylatro_agent.reward import DEFAULT_REWARD_CONFIG
    from pylatro_agent.training.model_generate import load_records
    from pylatro_agent.value_head import outcome_nll

    device = torch.device(a.device)
    ens = CriticEnsemble(_base(a.checkpoint, device, a.precision), a.members, a.layers).to(device)
    records = load_records(a.games_dir, reward_config=DEFAULT_REWARD_CONFIG)
    opt = torch.optim.AdamW(ens.members.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(records) / a.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(Path(a.out).with_suffix("")) + "_tb")
    log.info("records=%d steps=%d members=%d trainable layers=%d", len(records), steps, a.members, a.layers)
    step, t0 = 0, time.monotonic()
    ens.train()
    ens.base.eval()  # the frozen prefix runs without dropout
    for _epoch in range(a.epochs):
        for recs, batch in _batches(records, records.shuffled_indices(), a.batch_size, device):
            w = torch.tensor(_poisson_weights([r["seed"] for r in recs], a.members).T, device=device)
            probs = ens(batch)
            losses = []
            for m in range(a.members):
                mask = batch["terminal_outcome_mask"].float()
                sel = probs[m].clamp_min(1e-8).gather(1, batch["terminal_outcome_target"].long()[:, None]).squeeze(1)
                losses.append(-(sel.log() * w[m] * mask).sum() / (w[m] * mask).sum().clamp_min(1.0))
            loss = torch.stack(losses).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ens.members.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                writer.add_scalar("ensemble/nll_mean", loss.item() / a.members, step)
                with torch.no_grad():
                    pw = probs[:, :, -1]
                    writer.add_scalar("ensemble/pwin_member_std", pw.std(0).mean().item(), step)
            if step % 500 == 0:
                log.info("step %d/%d nll/member %.4f %.2fs/step", step, steps, loss.item() / a.members,
                         (time.monotonic() - t0) / step)
                if device.type == "mps":
                    torch.mps.empty_cache()
    torch.save({"members": a.members, "layers": a.layers, "precision": a.precision,
                "checkpoint": str(a.checkpoint), "state_dict": ens.members.state_dict()}, a.out)
    log.info("saved %s", a.out)


@torch.inference_mode()
def evaluate(a):
    """Held-out calibration of each member and of the mean; does the spread track the error?"""
    from pylatro_agent.reward import DEFAULT_REWARD_CONFIG
    from pylatro_agent.training.model_generate import load_records

    device = torch.device(a.device)
    ens = load_ensemble(a.checkpoint, a.ensemble, device)
    records = load_records(a.heldout, reward_config=DEFAULT_REWARD_CONFIG)
    pw, won, ante = [], [], []
    for recs, batch in _batches(records, np.arange(len(records)), 256, device):
        pw.append(ens(batch)[:, :, -1].float().cpu().numpy())
        won.extend(bool(r["won"]) for r in recs)
        ante.extend(int(r["obs"]["scalars"][2]) for r in recs)
    pw = np.concatenate(pw, axis=1)
    won, ante = np.asarray(won, dtype=np.float32), np.asarray(ante)
    mean, std = pw.mean(0), pw.std(0)
    const = won.mean() * (1 - won.mean())
    print(f"held-out records {len(won)}, win rate {won.mean():.3f}, constant brier {const:.4f}")
    for m in range(pw.shape[0]):
        print(f"  member {m}: brier {np.mean((pw[m] - won) ** 2):.4f}")
    err = (mean - won) ** 2
    print(f"  ensemble mean: brier {err.mean():.4f}")
    for q in (0.25, 0.5, 0.75, 0.9):
        print(f"  spread quantile {q}: {np.quantile(std, q):.4f}")
    order = np.argsort(std)
    for name, idx in (("lowest-spread third", order[: len(order) // 3]), ("highest-spread third", order[-len(order) // 3:])):
        print(f"  {name}: brier {err[idx].mean():.4f} mean spread {std[idx].mean():.4f}")
    for A in range(1, 9):
        s = ante == A
        if s.any():
            print(f"  ante {A}: n={s.sum():6d} brier {err[s].mean():.4f} mean spread {std[s].mean():.4f}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("checkpoint", type=Path)
    t.add_argument("games_dir", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--members", type=int, default=5)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--precision", default="bf16" if torch.cuda.is_available() else "fp32")
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    e = sub.add_parser("eval")
    e.add_argument("checkpoint", type=Path)
    e.add_argument("ensemble", type=Path)
    e.add_argument("heldout", type=Path)
    e.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
