"""v24 PPO: complete-game critic labels, an attention critic, PPG-style critic phases, and a critic that
dictates shop/pack decisions through afterstate values.

usage: train.py OUT [--init CKPT] [--resume OUT/checkpoints/vXXX.pt] [--updates 150] ...

Per update (about 7,680 decisions of completed games, ~45 games):
  * games run whole in --slots parallel slots at the rollout temperature (danger temperature on Ante-1
    and dangerous hands); every row is labelled with its own game's outcome (no rollout boundary);
  * critic: AttnCritic on the trunk, outcome NLL on every row (trunk detached in the main phase);
    every --aux-every updates a critic phase trains trunk+critic on the last --aux-window updates'
    rows with a KL penalty that keeps the policy where it was (Phasic Policy Gradient);
  * blind rows (play/discard/blind select): PPO-clip with GAE(gamma=1, lambda) on the new critic;
  * shop and booster-pack rows: every legal action's afterstate is scored by the critic
    (Q(a) = mean win_prob over resampled outcomes for random actions such as reroll or opening a pack),
    and the policy is trained toward pi* ∝ pi_old exp(Q/beta) with KL(pi*||pi_old) = --shop-eps;
  * a small k3 KL anchor to the initial policy on every row.
The first --warmup updates train only the critic (trunk frozen), so the critic is useful before it
dictates anything.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v24lib import SHOP_PHASES, AttnCritic, EnvPool, expanded_log_probs, forward, pack, shop_target, trunk, unpack  # noqa: E402

from pylatro_agent.action_grammar import ActionGrammarDistribution  # noqa: E402
from pylatro_agent.survival import terminal_outcome_class  # noqa: E402
from pylatro_agent.training.ppo_observations import _obs_dicts_to_batch  # noqa: E402
from pylatro_agent.training.ppo_policy import _policy_temperature_for_scalars  # noqa: E402
from pylatro_agent.value_head import outcome_nll  # noqa: E402

U550 = "ablations/v22/ppo_g/checkpoints/ppo_update550.pt"


def args_():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--init", default=U550)
    ap.add_argument("--resume")
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--rows", type=int, default=7680, help="completed-game decisions per update")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro", type=int, default=128)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--critic-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ref-kl", type=float, default=0.01)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--shop-coeff", type=float, default=1.0)
    ap.add_argument("--shop-eps", type=float, default=0.2)
    ap.add_argument("--chance-samples", type=int, default=4)
    ap.add_argument("--critic-window", type=int, default=16)
    ap.add_argument("--critic-rows", type=int, default=8192)
    ap.add_argument("--aux-every", type=int, default=4)
    ap.add_argument("--aux-window", type=int, default=4)
    ap.add_argument("--aux-rows", type=int, default=16384)
    ap.add_argument("--aux-lr", type=float, default=1e-5)
    ap.add_argument("--aux-clone", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=1.5)
    ap.add_argument("--danger-temp", type=float, default=1.0)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--seed-start", type=int, default=30_000_000)
    ap.add_argument("--device", default="mps")
    return ap.parse_args()


# --------------------------------------------------------------------------- helpers


def collate(obs_list, device):
    return _obs_dicts_to_batch([unpack(o) if o["action_mask"].shape[0] != 17327 else o for o in obs_list], device)


def is_holdout(seed, frac):
    return (seed * 2654435761 % 2**32) / 2**32 < frac


def gae(values, won, lam):
    """gamma = 1, reward 1 at the end of a won game."""
    T = len(values)
    adv = np.zeros(T, np.float32)
    last = 0.0
    for t in reversed(range(T)):
        nxt = values[t + 1] if t + 1 < T else 0.0
        r = float(won) if t == T - 1 else 0.0
        delta = r + nxt - values[t]
        last = delta + lam * last
        adv[t] = last
    return adv


class Game:
    def __init__(self, seed):
        self.seed = seed
        self.rows = []


# --------------------------------------------------------------------------- main


def main():
    a = args_()
    torch.manual_seed(0)
    np.random.seed(0)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "checkpoints").mkdir(exist_ok=True)
    device = torch.device(a.device)
    from torch.utils.tensorboard import SummaryWriter

    from pylatro import load_game_data
    from pylatro_agent.vocab import build_vocab
    from pylatro_agent.watch import _load_model

    vocab = build_vocab(load_game_data())
    base_payload = torch.load(a.init, map_location="cpu", weights_only=False)
    model, _ = _load_model(a.init, vocab, device)
    ref, _ = _load_model(a.init, vocab, device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    critic = AttnCritic(model.config.d_model).to(device)
    opt = torch.optim.Adam([{"params": list(model.parameters()), "lr": a.lr, "name": "policy"},
                            {"params": list(critic.parameters()), "lr": a.critic_lr, "name": "critic"}],
                           eps=1e-5)
    update, seed_cursor = 0, a.seed_start
    if a.resume:
        st = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["state_dict"])
        critic.load_state_dict(st["v24"]["critic"])
        opt.load_state_dict(st["v24"]["optimizer"])
        update, seed_cursor = st["v24"]["update"], st["v24"]["seed_cursor"]
    temp_cfg = SimpleNamespace(rollout_temperature=a.temp, danger_rollout_temperature=a.danger_temp,
                               danger_death_probability_threshold=0.35)
    writer = SummaryWriter(str(a.out / "events"))
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))

    def save(tag):
        payload = {k: v for k, v in base_payload.items() if k != "optimizer_state_dict"}
        payload["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
        payload["update_count"] = update
        payload["v24"] = {"critic": critic.state_dict(), "optimizer": opt.state_dict(), "update": update,
                          "seed_cursor": seed_cursor, "args": vars(a) | {"out": str(a.out)}}
        path = a.out / "checkpoints" / f"v24_update{tag}.pt"
        torch.save(payload, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        return path

    pool = EnvPool(a.workers, max_steps=32, chance_samples=a.chance_samples)
    slots: dict[int, Game] = {}
    obs: dict[int, dict] = {}
    phase: dict[int, str] = {}
    finished: list[Game] = []
    replay: list[list[dict]] = []
    hold_window: list[list[tuple]] = []

    def next_seed():
        nonlocal seed_cursor
        s = seed_cursor
        seed_cursor += 1
        return s

    def start(n):
        seeds = [next_seed() for _ in range(n)]
        for s, (o, ph) in pool.reset(seeds).items():
            slots[s], obs[s], phase[s] = Game(s), o, ph

    start(a.slots)
    try:
        while update < a.updates:
            if (a.out / "stop_request.json").exists():
                break
            t0 = time.time()
            critic_dictates = update >= a.warmup
            stats = {"stalled": 0, "chance_actions": 0, "afterstates": 0}
            # ---------------- collection
            model.eval()
            critic.eval()
            while sum(len(g.rows) for g in finished) < a.rows:
                seeds = sorted(slots)
                with torch.no_grad():
                    batch = _obs_dicts_to_batch([obs[s] for s in seeds], device)
                    temps = _policy_temperature_for_scalars(batch["scalars"], temp_cfg)
                    dist, values, _ = forward(model, critic, batch, temperature=temps)
                    actions = dist.sample()
                    logps = dist.log_prob(actions).float().cpu().numpy()
                    vals = values["win_prob"].float().cpu().numpy()
                    temps_np = (temps if isinstance(temps, torch.Tensor) else torch.full((len(seeds),), temps))
                    temps_np = temps_np.float().cpu().numpy()
                    actions = actions.cpu().numpy()
                    shop_idx = [i for i, s in enumerate(seeds) if phase[s] in SHOP_PHASES] if critic_dictates else []
                    base_lp = {}
                    if shop_idx:
                        d1 = ActionGrammarDistribution(dist.output, batch["action_mask"], temperature=1.0,
                                                       tokens=batch["tokens"],
                                                       hand_ar_mixture_eps=model.config.hand_ar_mixture_eps)
                        rows, acts = [], []
                        for i in shop_idx:
                            legal = np.flatnonzero(obs[seeds[i]]["action_mask"])
                            rows += [i] * len(legal)
                            acts += legal.tolist()
                        lp = expanded_log_probs(d1, torch.tensor(rows, device=device),
                                                torch.tensor(acts, device=device)).float().cpu().numpy()
                        k = 0
                        for i in shop_idx:
                            n = int(obs[seeds[i]]["action_mask"].sum())
                            base_lp[i] = (np.array(acts[k:k + n]), lp[k:k + n])
                            k += n
                requests = []
                for i, s in enumerate(seeds):
                    g = slots[s]
                    row = {"obs": pack(obs[s]), "action": int(actions[i]), "logp": float(logps[i]),
                           "value": float(vals[i]), "temp": float(temps_np[i]), "shop": i in base_lp}
                    if i in base_lp:
                        row["legal"], row["base_lp"] = base_lp[i]
                    g.rows.append(row)
                    requests.append((s, int(actions[i]), i in base_lp, f"{s}:{len(g.rows)}"))
                results = pool.step(requests)
                # afterstate values
                pending, flat = [], []
                for s in seeds:
                    res = results[s]
                    if res["afters"]:
                        row = slots[s].rows[-1]
                        q = []
                        for act, samples in res["afters"]:
                            stats["chance_actions"] += len(samples) > 1
                            entry = []
                            for smp in samples:
                                if isinstance(smp, tuple):
                                    entry.append(float(smp[1]))
                                else:
                                    entry.append(len(flat))
                                    flat.append(smp)
                            q.append(entry)
                        pending.append((row, [act for act, _ in res["afters"]], q))
                stats["afterstates"] += len(flat)
                if flat:
                    wp = np.zeros(len(flat), np.float32)
                    with torch.no_grad():
                        for c in range(0, len(flat), 512):
                            b = _obs_dicts_to_batch(flat[c:c + 512], device)
                            _, v, _ = forward(model, critic, b, policy=False)
                            wp[c:c + 512] = v["win_prob"].float().cpu().numpy()
                    for row, acts_, q in pending:
                        qa = np.array([np.mean([wp[e] if isinstance(e, int) else e for e in entry]) for entry in q])
                        assert np.array_equal(np.array(acts_), row["legal"])
                        row["q"] = qa
                done = []
                for s in seeds:
                    res = results[s]
                    if res["done"]:
                        g = slots.pop(s)
                        obs.pop(s)
                        phase.pop(s)
                        if res["stalled"]:
                            stats["stalled"] += 1
                        else:
                            g.won, g.final_ante = res["won"], res["ante"]
                            finished.append(g)
                        done.append(s)
                    else:
                        obs[s], phase[s] = res["obs"], res["phase"]
                if done:
                    start(len(done))
            games = finished
            finished = []
            collect_s = time.time() - t0
            # ---------------- assemble
            rows = []
            for g in games:
                vals = np.array([r["value"] for r in g.rows], np.float32)
                adv = gae(vals, g.won, a.lam)
                cls = terminal_outcome_class(won=g.won, final_ante=min(g.final_ante, 9) if g.won else g.final_ante)
                hold = is_holdout(g.seed, a.holdout)
                for t, r in enumerate(g.rows):
                    r["adv"], r["cls"], r["won"], r["hold"] = float(adv[t]), cls, float(g.won), hold
                    r["ante"] = int(r["obs"]["scalars"][2])
                    if r["shop"] and "q" in r:
                        lp_old = r["base_lp"]
                        r["target"], r["beta"] = shop_target(lp_old, r["q"], a.shop_eps)
                    rows.append(r)
            blind = [r for r in rows if not (r["shop"] and "target" in r)]
            badv = np.array([r["adv"] for r in blind], np.float32)
            mu, sd = badv.mean(), badv.std() + 1e-8
            for r in blind:
                r["nadv"] = float(np.clip((r["adv"] - mu) / sd, -4, 4))
            # ---------------- metrics from collection (critic at collection time)
            m = {"rollout/win_rate": float(np.mean([g.won for g in games])), "rollout/games": len(games),
                 "rollout/rows": len(rows), "rollout/stalled": stats["stalled"],
                 "rollout/afterstates": stats["afterstates"], "rollout/chance_actions": stats["chance_actions"]}
            hold_window.append([(r["value"], r["won"], r["ante"]) for r in rows if r["hold"]])
            del hold_window[:-10]
            hold = [h for u in hold_window for h in u]
            m["critic_holdout/rows_window"] = len(hold)
            for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8), (1, 8)):
                sel = [h for h in hold if lo <= h[2] <= hi]
                if len(sel) > 200:
                    p = np.array([h[0] for h in sel])
                    y = np.array([h[1] for h in sel])
                    brier = float(((p - y) ** 2).mean())
                    clim = float(y.mean() * (1 - y.mean()))
                    m[f"critic_holdout/brier_ante{lo}-{hi}"] = brier
                    m[f"critic_holdout/skill_ante{lo}-{hi}"] = 1 - brier / max(clim, 1e-6)
                    m[f"critic_holdout/pred_minus_actual_ante{lo}-{hi}"] = float(p.mean() - y.mean())
            shop_rows = [r for r in rows if "target" in r]
            if shop_rows:
                m["shop/rows"] = len(shop_rows)
                m["shop/beta_median"] = float(np.median([r["beta"] for r in shop_rows]))
                kls, flips, took_best, gaps = [], [], [], []
                for r in shop_rows:
                    p_old = np.exp(r["base_lp"] - r["base_lp"].max())
                    p_old /= p_old.sum()
                    t = r["target"]
                    kls.append(float((t * (np.log(t + 1e-12) - np.log(p_old + 1e-12))).sum()))
                    flips.append(int(np.argmax(t) != np.argmax(p_old)))
                    took_best.append(int(r["legal"][np.argmax(r["q"])] == r["action"]))
                    gaps.append(float(r["q"].max() - r["q"][np.argmax(p_old)]))
                m["shop/kl_target_old"] = float(np.mean(kls))
                m["shop/argmax_flip_rate"] = float(np.mean(flips))
                m["shop/took_critic_best"] = float(np.mean(took_best))
                m["shop/q_gap_best_vs_policy_top"] = float(np.mean(gaps))
            # ---------------- optimise
            t1 = time.time()
            model.eval()  # PPO here trains without dropout, as the existing PPO does
            critic.train()
            warm = update < a.warmup
            for gpar in opt.param_groups:
                gpar["lr"] = (0.0 if warm else a.lr) if gpar["name"] == "policy" else (
                    a.critic_lr)
            train_rows = rows
            agg = {k: [] for k in ("pg", "shop_ce", "ref_kl", "nll", "clipfrac", "kl_behav")}
            base_kl = None
            stopped_epoch = a.epochs
            for epoch in range(0 if warm else a.epochs):
                order = np.random.permutation(len(train_rows))
                ep_kl = []
                n_micro = 0
                opt.zero_grad(set_to_none=True)
                for c in range(0, len(order), a.micro):
                    mb = [train_rows[j] for j in order[c:c + a.micro]]
                    batch = collate([r["obs"] for r in mb], device)
                    temps = _policy_temperature_for_scalars(batch["scalars"], temp_cfg)
                    dist, _, _ = forward(model, None, batch, temperature=temps)
                    n = len(mb)
                    loss = torch.zeros((), device=device)
                    if True:
                        acts = torch.tensor([r["action"] for r in mb], device=device)
                        lp = dist.log_prob(acts)
                        old = torch.tensor([r["logp"] for r in mb], device=device)
                        log_r = (old - lp).clamp(-20, 20)
                        k3 = (log_r.exp() - 1 - log_r)
                        ep_kl.append(float(k3.mean()))
                        bl = torch.tensor([("nadv" in r) for r in mb], device=device)
                        if bl.any():
                            adv = torch.tensor([r.get("nadv", 0.0) for r in mb], device=device)
                            ratio = (lp - old).exp()
                            s1, s2 = ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv
                            pg = -(torch.min(s1, s2) * bl).sum() / n
                            loss = loss + pg
                            agg["pg"].append(float(pg))
                            agg["clipfrac"].append(float((((ratio - 1).abs() > a.clip) & bl).float().sum() / bl.sum()))
                        si = [i for i, r in enumerate(mb) if "target" in r]
                        if si:
                            d1 = ActionGrammarDistribution(dist.output, batch["action_mask"], temperature=1.0,
                                                           tokens=batch["tokens"],
                                                           hand_ar_mixture_eps=model.config.hand_ar_mixture_eps)
                            rr, aa, ww = [], [], []
                            for i in si:
                                rr += [i] * len(mb[i]["legal"])
                                aa += mb[i]["legal"].tolist()
                                ww += mb[i]["target"].tolist()
                            lpx = expanded_log_probs(d1, torch.tensor(rr, device=device), torch.tensor(aa, device=device))
                            ce = -(torch.tensor(ww, device=device, dtype=lpx.dtype) * lpx).sum() / n
                            loss = loss + a.shop_coeff * ce
                            agg["shop_ce"].append(float(ce) * n / len(si))
                        if a.ref_kl > 0:
                            with torch.no_grad():
                                rdist, _, _ = forward(ref, None, batch, temperature=temps)
                                rlp = rdist.log_prob(acts)
                            lr_ = (rlp - lp).clamp(-20, 20)
                            rk = (lr_.exp() - 1 - lr_).mean()
                            loss = loss + a.ref_kl * rk
                            agg["ref_kl"].append(float(rk))
                    (loss / a.accum).backward()
                    n_micro += 1
                    if n_micro % a.accum == 0 or c + a.micro >= len(order):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                if not warm and ep_kl:
                    mean_kl = float(np.mean(ep_kl))
                    if base_kl is None:
                        base_kl = mean_kl
                    elif mean_kl - base_kl > a.target_kl:
                        stopped_epoch = epoch + 1
                        break
            for k, v in agg.items():
                if v:
                    m[f"train/{k}"] = float(np.mean(v))
            m["train/epochs"] = stopped_epoch
            # ---------------- critic phase (PPG auxiliary)
            replay.append([{k: r[k] for k in ("obs", "action", "logp", "temp", "cls", "hold")} for r in rows])
            replay = replay[-max(a.aux_window, a.critic_window):]
            # ---------------- critic step: one pass over a sample of the sliding window (trunk detached).
            # Each row is seen about once over its life, so the critic cannot memorise individual games.
            tc = time.time()
            crit_rows = [r for u in replay[-a.critic_window:] for r in u if not r["hold"]]
            pick = np.random.choice(len(crit_rows), min(a.critic_rows, len(crit_rows)), replace=False)
            for gpar in opt.param_groups:
                gpar["lr"] = 0.0 if gpar["name"] == "policy" else a.critic_lr
            crit_nll = []
            opt.zero_grad(set_to_none=True)
            for c in range(0, len(pick), a.micro * a.accum):
                mb = [crit_rows[j] for j in pick[c:c + a.micro * a.accum]]
                batch = collate([r["obs"] for r in mb], device)
                with torch.no_grad():
                    x, attention_mask = trunk(model, batch)
                values = critic(x, attention_mask, batch["scalars"])
                nll = outcome_nll(values["outcome_probabilities"], torch.tensor([r["cls"] for r in mb], device=device))
                nll.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                crit_nll.append(float(nll.detach()))
            m["critic/train_nll"] = float(np.mean(crit_nll))
            m["critic/window_rows"] = len(crit_rows)
            m["time/critic_s"] = time.time() - tc
            if not warm and a.aux_every > 0 and (update + 1) % a.aux_every == 0:
                ta = time.time()
                pool_rows = [r for u in replay for r in u if not r["hold"]]
                pick = np.random.choice(len(pool_rows), min(a.aux_rows, len(pool_rows)), replace=False)
                snap = copy.deepcopy(model).eval()
                for gpar in opt.param_groups:
                    gpar["lr"] = a.aux_lr if gpar["name"] == "policy" else a.critic_lr
                aux_nll, aux_kl = [], []
                n_micro = 0
                opt.zero_grad(set_to_none=True)
                for c in range(0, len(pick), a.micro):
                    mb = [pool_rows[j] for j in pick[c:c + a.micro]]
                    batch = collate([r["obs"] for r in mb], device)
                    temps = _policy_temperature_for_scalars(batch["scalars"], temp_cfg)
                    dist, values, _ = forward(model, critic, batch, temperature=temps, critic_grad_to_trunk=True)
                    acts = torch.tensor([r["action"] for r in mb], device=device)
                    with torch.no_grad():
                        sdist, _, _ = forward(snap, None, batch, temperature=temps)
                        slp = sdist.log_prob(acts)
                    lp = dist.log_prob(acts)
                    lr_ = (slp - lp).clamp(-20, 20)
                    kl = (lr_.exp() - 1 - lr_).mean()
                    nll = outcome_nll(values["outcome_probabilities"],
                                      torch.tensor([r["cls"] for r in mb], device=device))
                    ((nll + a.aux_clone * kl) / a.accum).backward()
                    aux_nll.append(float(nll))
                    aux_kl.append(float(kl))
                    n_micro += 1
                    if n_micro % a.accum == 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                del snap
                m["aux/nll"] = float(np.mean(aux_nll))
                m["aux/policy_kl"] = float(np.mean(aux_kl))
                m["aux/seconds"] = time.time() - ta
            update += 1
            m["time/collect_s"] = collect_s
            m["time/optimise_s"] = time.time() - t1
            m["time/update_s"] = time.time() - t0
            for k, v in m.items():
                writer.add_scalar(k, v, update)
            writer.flush()
            with (a.out / "log.jsonl").open("a") as f:
                f.write(json.dumps({"update": update, **m}) + "\n")
            print(f"u{update} win {m['rollout/win_rate']:.3f} games {len(games)} rows {len(rows)} "
                  f"skill12 {m.get('critic_holdout/skill_ante1-2', float('nan')):+.3f} "
                  f"skill all {m.get('critic_holdout/skill_ante1-8', float('nan')):+.3f} "
                  f"flip {m.get('shop/argmax_flip_rate', float('nan')):.3f} "
                  f"collect {collect_s:.0f}s total {m['time/update_s']:.0f}s", flush=True)
            if update % a.ckpt_every == 0 or update == a.warmup:
                save(update)
    finally:
        save(f"{update}_last")
        pool.close()
        writer.close()


if __name__ == "__main__":
    main()
