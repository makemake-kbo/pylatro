"""v29: PPO from v25 u200 on the corrected environment, with updates large enough to carry a signal.

usage: ppo_run.py OUT [--resume OUT/checkpoints/ppo_updateN.pt] [--hours 5] [--games 360] [--temp 1.5] ...

Against v25 (ablations/v25/ppo_run.py):
  1. The observation and environment are v21: upcoming/Boss targets, offered enhancements, no hidden cards, and
     the policy picks the cards of Tarots it takes from packs. New inputs start at zero and get --new-lr.
  2. --games 360 complete games per update (v25: ~45) and one epoch (v25: 4). At 45 games two separate
     measurements found no policy-gradient signal.
  3. No KL anchor to the 50.7% clone.
Unchanged: win-only reward, GAE(1, 0.99) on P(win), clip 0.1, temperature 1.5 (1.0 on danger hands), White stake.

Critic skill is logged on all games: a value is stored before anything has trained on its game.
Rows inside an optimiser batch are grouped by length, so short states skip padding; the gradient is unchanged.
--hours stops after the update that passes the limit. The last checkpoint is the one to evaluate, decided here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ablations/v24"))
from v24lib import EnvPool, pack, unpack  # noqa: E402

from pylatro_agent.constants import CURRENT_ANTE_SCALAR_INDEX, WIN_ANTE_SCALAR_INDEX  # noqa: E402
from pylatro_agent.survival import terminal_outcome_class  # noqa: E402
from pylatro_agent.training.ppo_observations import _obs_dicts_to_batch  # noqa: E402
from pylatro_agent.training.ppo_policy import _grammar_distribution, _policy_temperature_for_scalars  # noqa: E402
from pylatro_agent.value_head import outcome_nll  # noqa: E402

NEW_INPUTS = ("embedding.meta_emb.upcoming_proj.", "embedding.shop_emb.enhancement_emb.")


def args_():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--init", default="ablations/v29/u200_v21.pt")
    ap.add_argument("--resume")
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--hours", type=float, default=1000.0)
    ap.add_argument("--slots", type=int, default=96)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--games", type=int, default=360)
    ap.add_argument("--micro", type=int, default=128)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--new-lr", type=float, default=1e-4, help="the zero-initialised v21 inputs")
    ap.add_argument("--value-lr", type=float, default=3e-5, help="value-head parameters")
    ap.add_argument("--value-coeff", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.99)
    ap.add_argument("--target-kl", type=float, default=0.01, help="end the update once its KL passes this")
    ap.add_argument("--temp", type=float, default=1.5)
    ap.add_argument("--danger-temp", type=float, default=1.0)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=100_000_000)
    ap.add_argument("--device", default="mps")
    return ap.parse_args()


def safe_ante(batch):
    """Clamp the critic's current Ante into [1, win Ante] (an Ante-reducing voucher can give Ante 0)."""
    s = batch["scalars"]
    cur, goal = s[:, CURRENT_ANTE_SCALAR_INDEX], s[:, WIN_ANTE_SCALAR_INDEX]
    s[:, CURRENT_ANTE_SCALAR_INDEX] = torch.maximum(torch.ones_like(cur), torch.minimum(cur, goal))
    return batch


def gae(values, won, lam):
    """gamma = 1, reward 1 at the end of a won game, V = P(win)."""
    adv = np.zeros(len(values), np.float32)
    last = 0.0
    for t in reversed(range(len(values))):
        nxt = values[t + 1] if t + 1 < len(values) else 0.0
        r = float(won) if t == len(values) - 1 else 0.0
        last = r + nxt - values[t] + lam * last
        adv[t] = last
    return adv


def provenance():
    def git(*cmd):
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout

    files = [Path(__file__), ROOT / "ablations/v24/v24lib.py"]
    return {"commit": git("rev-parse", "HEAD").strip(),
            "diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(),
            "files": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}


def main():
    a = args_()
    started = time.time()
    torch.manual_seed(0)
    np.random.seed(0)
    (a.out / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    from torch.utils.tensorboard import SummaryWriter

    from pylatro import load_game_data
    from pylatro_agent.vocab import build_vocab
    from pylatro_agent.watch import _load_model

    base = torch.load(a.init, map_location="cpu", weights_only=False)
    model, _ = _load_model(a.init, build_vocab(load_game_data()), device)  # eval mode: no dropout anywhere
    named = dict(model.named_parameters())
    new = [p for n, p in named.items() if n.startswith(NEW_INPUTS)]
    head = [p for n, p in named.items() if n.startswith("value_head.")]
    special = {id(p) for p in (*new, *head)}
    opt = torch.optim.Adam([
        {"params": [p for p in named.values() if id(p) not in special], "lr": a.lr},
        {"params": head, "lr": a.value_lr},
        {"params": new, "lr": a.new_lr}], eps=1e-5)
    update, seed_cursor, runs = 0, a.seed_start, []
    if a.resume:
        st = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["v29"]["optimizer"])
        update, seed_cursor, runs = (st["v29"][k] for k in ("update", "seed_cursor", "runs"))
    runs = [*runs, {"from_update": update, "args": {k: str(v) for k, v in vars(a).items()}, **provenance()}]
    (a.out / "args.json").write_text(json.dumps(runs, indent=1))
    temp_cfg = SimpleNamespace(rollout_temperature=a.temp, danger_rollout_temperature=a.danger_temp,
                               danger_death_probability_threshold=0.35)
    writer = SummaryWriter(str(a.out / "events"))

    def save(tag):
        payload = {**base, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "update_count": update,
                   "v29": {"optimizer": opt.state_dict(), "update": update, "seed_cursor": seed_cursor, "runs": runs}}
        path = a.out / "checkpoints" / f"ppo_update{tag}.pt"
        torch.save(payload, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    pool = EnvPool(a.workers, max_steps=32, chance_samples=1)
    games, obs, finished = {}, {}, []

    def start(n):
        nonlocal seed_cursor
        seeds = list(range(seed_cursor, seed_cursor + n))
        seed_cursor += n
        for s, (o, _) in pool.reset(seeds).items():
            games[s], obs[s] = {"seed": s, "rows": []}, o

    start(a.slots)
    try:
        while update < a.updates and time.time() - started < a.hours * 3600:
            if (a.out / "stop_request.json").exists():
                break
            t0, stalled = time.time(), 0
            # ---------------- collection: whole games; unfinished ones carry over to the next update
            while len(finished) < a.games:
                seeds = sorted(games)
                with torch.no_grad():
                    batch = safe_ante(_obs_dicts_to_batch([obs[s] for s in seeds], device))
                    dist, values = _grammar_distribution(
                        model, batch, temperature=_policy_temperature_for_scalars(batch["scalars"], temp_cfg))
                    actions = dist.sample()
                    logps = dist.log_prob(actions).float().cpu().numpy()
                    vals = values["win_prob"].float().cpu().numpy()
                    actions = actions.cpu().numpy()
                for i, s in enumerate(seeds):
                    games[s]["rows"].append({"obs": pack(obs[s]), "action": int(actions[i]), "logp": float(logps[i]),
                                             "value": float(vals[i])})
                results = pool.step([(s, int(actions[i]), False, "") for i, s in enumerate(seeds)])
                done = 0
                for s in seeds:
                    res = results[s]
                    if not res["done"]:
                        obs[s] = res["obs"]
                        continue
                    g = games.pop(s)
                    obs.pop(s)
                    done += 1
                    if res["stalled"]:
                        stalled += 1
                    else:
                        g["won"], g["final_ante"] = res["won"], res["ante"]
                        finished.append(g)
                if done:
                    start(done)
            batch_games, finished = finished, []
            collect_s = time.time() - t0
            # ---------------- assemble
            rows = []
            for g in batch_games:
                adv = gae(np.array([r["value"] for r in g["rows"]], np.float32), g["won"], a.lam)
                cls = terminal_outcome_class(won=g["won"], final_ante=max(1, g["final_ante"]))
                for t, r in enumerate(g["rows"]):
                    r.update(adv=float(adv[t]), cls=cls, won=float(g["won"]), ante=int(r["obs"]["scalars"][2]),
                             length=int(r["obs"]["attention_mask"].sum()))
                    rows.append(r)
            advs = np.array([r["adv"] for r in rows], np.float32)
            mu, sd = advs.mean(), advs.std() + 1e-8
            m = {"rollout/win_rate": float(np.mean([g["won"] for g in batch_games])),
                 "rollout/games": len(batch_games), "rollout/rows": len(rows), "rollout/stalled": stalled,
                 "rollout/final_ante": float(np.mean([g["final_ante"] for g in batch_games])), "adv/raw_std": float(sd)}
            for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8), (1, 8)):
                sel = [r for r in rows if lo <= r["ante"] <= hi]
                p, y = np.array([r["value"] for r in sel]), np.array([r["won"] for r in sel])
                variance = max(y.mean() * (1 - y.mean()), 1e-6)
                m[f"critic/skill_ante{lo}-{hi}"] = float(1 - ((p - y) ** 2).mean() / variance)
                m[f"critic/pred_minus_actual_ante{lo}-{hi}"] = float(p.mean() - y.mean())
            # ---------------- one epoch
            t1 = time.time()
            agg = {k: [] for k in ("pg", "nll", "clipfrac", "kl", "entropy_mc", "grad_norm")}
            order = np.random.permutation(len(rows))
            size = a.micro * a.accum
            steps, stopped = 0, 0
            for b in range(0, len(order), size):
                chosen = sorted((rows[j] for j in order[b:b + size]), key=lambda r: r["length"])
                if len(chosen) < size // 2 and steps:
                    break  # a short last batch would take a full-size step
                kl_batch = []
                for c in range(0, len(chosen), a.micro):
                    mb = chosen[c:c + a.micro]
                    batch = safe_ante(_obs_dicts_to_batch([unpack(r["obs"]) for r in mb], device))
                    dist, values = _grammar_distribution(
                        model, batch, temperature=_policy_temperature_for_scalars(batch["scalars"], temp_cfg))
                    lp = dist.log_prob(torch.tensor([r["action"] for r in mb], device=device))
                    old = torch.tensor([r["logp"] for r in mb], device=device)
                    adv = torch.tensor([float(np.clip((r["adv"] - mu) / sd, -4, 4)) for r in mb], device=device)
                    ratio = (lp - old).exp()
                    pg = -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                    classes = torch.tensor([r["cls"] for r in mb], device=device)
                    nll = outcome_nll(values["outcome_probabilities"], classes)
                    ((pg + a.value_coeff * nll) * len(mb) / len(chosen)).backward()
                    with torch.no_grad():
                        log_r = (lp - old).clamp(-20, 20)
                        stats = torch.stack([pg, nll, ((ratio - 1).abs() > a.clip).float().mean(),
                                             (log_r.exp() - 1 - log_r).mean(), -lp.mean()]).cpu().tolist()
                    for k, v in zip(("pg", "nll", "clipfrac", "kl", "entropy_mc"), stats, strict=True):
                        agg[k].append(v)
                    kl_batch.append(stats[3])
                agg["grad_norm"].append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)))
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
                if float(np.mean(agg["kl"][-4 * a.accum:])) > a.target_kl and steps >= 4:
                    stopped = 1
                    break
            m.update({f"train/{k}": float(np.mean(v)) for k, v in agg.items()})
            m["train/kl_last"] = float(np.mean(kl_batch))
            m["train/steps"], m["train/kl_stopped"] = steps, stopped
            m["train/new_input_norm"] = float(sum(p.detach().norm() for p in new))
            update += 1
            m["time/collect_s"], m["time/optimise_s"] = collect_s, time.time() - t1
            for k, v in m.items():
                writer.add_scalar(k, v, update)
            writer.flush()
            with (a.out / "log.jsonl").open("a") as f:
                f.write(json.dumps({"update": update, **m}) + "\n")
            print(f"u{update} win {m['rollout/win_rate']:.3f} games {len(batch_games)} rows {len(rows)} "
                  f"skill {m['critic/skill_ante1-8']:+.3f} bias {m['critic/pred_minus_actual_ante1-8']:+.3f} "
                  f"kl {m['train/kl_last']:.4f} clip {m['train/clipfrac']:.3f} gnorm {m['train/grad_norm']:.2f} "
                  f"steps {steps} collect {collect_s:.0f}s optimise {m['time/optimise_s']:.0f}s", flush=True)
            if update % a.ckpt_every == 0:
                save(update)
    finally:
        save(f"{update}_last")
        pool.close()
        writer.close()


if __name__ == "__main__":
    main()
