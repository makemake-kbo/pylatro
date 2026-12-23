"""v28: v27 (Boss-headroom reward) plus Glass/Steel rewards.

Paired counterfactual on v25 u200's 185 Violet Vessel games (ablations/v25/vessel_cf_fit.py, +3 cards at the
Ante-8 shop, 16 paired rollouts): Steel on the cards the policy holds +7.0 pts (z 5.8); Glass on the cards it
scores +3.4 (z 4.1), Mult on the same cards +0.4; random placement Glass +1.1, Steel +4.0. Placement is what
counts, so rewards follow what the cards add to the score. Each played hand with scored Glass or held Steel is
re-scored exactly without them (worker side, v24lib track_enhancements); contribution = log2(score / score
without), separately for Glass and Steel (a scored Glass x2 = 1.0, a held Steel x1.5 = 0.58, less when it is
diluted by later additive Mult). So Glass pays in hands that score it, Steel in short hands that hold it.
  --enh-w         per log2 unit of a hand's score owed to Glass / Steel, every hand
  --enh-create-w  per log2 unit, to the step that made the card (Justice, Chariot, a pack), paid on the card's
                  first contributing hand (its share of that hand's contribution)
All enter like the headroom bonus (lambda-discounted to go, per-Ante batch baseline); the critic stays P(win).

v27: v25's PPO (complete-game labels, GAE gamma=1 lambda 0.99) plus a reward for Boss headroom.

usage: ppo_run.py OUT [--resume OUT/checkpoints/ppo_updateN.pt] [--updates 200] [--headroom-w 0.03] ...

Win-only reward pays for headroom only through the rare games it decides (Violet Vessel at Ante 8), and the
policy descends from v22, whose shaping capped "readiness" at 1.5x the current blind. Here each cleared Boss
from --headroom-min-ante on pays  w * clip(log2(headroom), 0, log2(cap)),  headroom = best single hand of
the round x hands available / the Boss target (1 = the best hand repeated just clears it). Smoke run at
u200: median headroom ~3.5 at Antes 4-5 and ~3 at 6-8 on cleared Bosses; best-hand x hands overstates a
round, and Vessel losers reach ~4x a normal boss's total, so the cap is 8 (max 0.09 per Boss at w 0.03). This is a real reward, not potential shaping: a potential term
telescopes away under gamma = 1 and could not change what the policy values.
The critic still predicts P(win) only. The bonus enters the advantage as its lambda-discounted sum to go,
minus that sum's batch mean at the same Ante (a state-independent baseline). White stake only by default.

Named ppo_run.py so ablations/v22/eval_ckpt.sh pauses it while it evaluates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v24"))
from v24lib import EnvPool, pack, stake_for_seed, unpack  # noqa: E402

from pylatro_agent.constants import CURRENT_ANTE_SCALAR_INDEX, WIN_ANTE_SCALAR_INDEX  # noqa: E402
from pylatro_agent.survival import terminal_outcome_class  # noqa: E402
from pylatro_agent.training.ppo_observations import _obs_dicts_to_batch  # noqa: E402
from pylatro_agent.training.ppo_policy import _grammar_distribution, _policy_temperature_for_scalars  # noqa: E402
from pylatro_agent.value_head import outcome_nll  # noqa: E402

U550 = "ablations/v22/ppo_g/checkpoints/ppo_update550.pt"
V20_L = "ablations/pilot_v68/arms/v20_L/checkpoints/supervised_epoch5.pt"
V25_U200 = "ablations/v25/run_a/checkpoints/ppo_update200.pt"


def args_():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--init", default=V25_U200)
    ap.add_argument("--ref", default=V20_L, help="KL anchor (v22 anchored to v20_L)")
    ap.add_argument("--resume")
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--rows", type=int, default=7680, help="completed-game decisions per update (v22: 30x256)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro", type=int, default=128)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--value-lr", type=float, default=1e-5, help="value-head parameters only")
    ap.add_argument("--value-coeff", type=float, default=0.5, help="outcome NLL weight (trunk shares it)")
    ap.add_argument("--value-epochs", type=int, default=1,
                    help="epochs that carry the value loss; more memorises the ~45 games of an update")
    ap.add_argument("--warmup", type=int, default=10, help="value-head-only updates before PPO")
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.99)
    ap.add_argument("--ref-kl", type=float, default=0.01)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=1.5)
    ap.add_argument("--danger-temp", type=float, default=1.0)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--seed-start", type=int, default=70_000_000)
    ap.add_argument("--enh-w", type=float, default=0.01)
    ap.add_argument("--enh-create-w", type=float, default=0.03)
    ap.add_argument("--headroom-w", type=float, default=0.03, help="bonus per log2 of Boss headroom")
    ap.add_argument("--headroom-cap", type=float, default=8.0, help="headroom beyond this earns nothing more")
    ap.add_argument("--headroom-min-ante", type=int, default=4)
    ap.add_argument("--green-frac", type=float, default=0.0, help="share of games at --green-stake")
    ap.add_argument("--green-stake", type=int, default=3)
    ap.add_argument("--device", default="mps")
    return ap.parse_args()


def safe_ante(batch):
    """Clamp the critic's current Ante into [1, win Ante]. Rare states (e.g. an Ante-reducing voucher at
    Ante 1) otherwise crash the hazard head; the environment already clamps post-win states."""
    s = batch["scalars"]
    cur, goal = s[:, CURRENT_ANTE_SCALAR_INDEX], s[:, WIN_ANTE_SCALAR_INDEX]
    bad = (cur < 1) | (cur > goal)
    if bool(bad.any()):
        print(f"clamped Ante values {cur[bad].tolist()} (win Ante {goal[bad].tolist()})", flush=True)
        s[:, CURRENT_ANTE_SCALAR_INDEX] = torch.maximum(torch.ones_like(cur), torch.minimum(cur, goal))
    return batch


def collate(obs_list, device):
    return safe_ante(_obs_dicts_to_batch([unpack(o) for o in obs_list], device))


def is_holdout(seed, frac):
    return (seed * 2654435761 % 2**32) / 2**32 < frac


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


def main():
    a = args_()
    torch.manual_seed(0)
    np.random.seed(0)
    (a.out / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    from torch.utils.tensorboard import SummaryWriter

    from pylatro import load_game_data
    from pylatro_agent.vocab import build_vocab
    from pylatro_agent.watch import _load_model

    vocab = build_vocab(load_game_data())
    base_payload = torch.load(a.init, map_location="cpu", weights_only=False)
    model, _ = _load_model(a.init, vocab, device)
    ref, _ = _load_model(a.ref, vocab, device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    head = set(id(p) for p in model.value_head.parameters())
    opt = torch.optim.Adam(
        [{"params": [p for p in model.parameters() if id(p) not in head], "lr": a.lr, "name": "trunk_policy"},
         {"params": list(model.value_head.parameters()), "lr": a.value_lr, "name": "value_head"}], eps=1e-5)
    update, seed_cursor = 0, a.seed_start
    if "v25" in base_payload and not a.resume:
        opt.load_state_dict(base_payload["v25"]["optimizer"])  # warm Adam moments from the init run
    if a.resume:
        st = torch.load(a.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["v25"]["optimizer"])
        update, seed_cursor = st["v25"]["update"], st["v25"]["seed_cursor"]
    temp_cfg = SimpleNamespace(rollout_temperature=a.temp, danger_rollout_temperature=a.danger_temp,
                               danger_death_probability_threshold=0.35)
    writer = SummaryWriter(str(a.out / "events"))
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))

    def save(tag):
        payload = {k: v for k, v in base_payload.items() if k != "optimizer_state_dict"}
        payload["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
        payload["update_count"] = update
        payload["v25"] = {"optimizer": opt.state_dict(), "update": update, "seed_cursor": seed_cursor,
                          "args": vars(a) | {"out": str(a.out)}}
        path = a.out / "checkpoints" / f"ppo_update{tag}.pt"
        torch.save(payload, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    pool = EnvPool(a.workers, max_steps=32, chance_samples=1, alt_stake_frac=a.green_frac, alt_stake=a.green_stake,
                   track_enhancements=True)
    games, obs, finished, hold_window = {}, {}, [], []

    def start(n):
        nonlocal seed_cursor
        seeds = list(range(seed_cursor, seed_cursor + n))
        seed_cursor += n
        for s, (o, _) in pool.reset(seeds).items():
            games[s], obs[s] = {"seed": s, "rows": [], "stake": stake_for_seed(s, a.green_frac, a.green_stake)}, o

    start(a.slots)
    try:
        while update < a.updates:
            if (a.out / "stop_request.json").exists():
                break
            t0 = time.time()
            stalled = 0
            # ---------------- collection: whole games
            model.eval()
            while sum(len(g["rows"]) for g in finished) < a.rows:
                seeds = sorted(games)
                with torch.no_grad():
                    batch = safe_ante(_obs_dicts_to_batch([obs[s] for s in seeds], device))
                    temps = _policy_temperature_for_scalars(batch["scalars"], temp_cfg)
                    dist, values = _grammar_distribution(model, batch, temperature=temps)
                    actions = dist.sample()
                    logps = dist.log_prob(actions).float().cpu().numpy()
                    vals = values["win_prob"].float().cpu().numpy()
                    actions = actions.cpu().numpy()
                for i, s in enumerate(seeds):
                    games[s]["rows"].append({"obs": pack(obs[s]), "action": int(actions[i]),
                                             "logp": float(logps[i]), "value": float(vals[i]), "bonus": 0.0,
                                             "ante": int(obs[s]["scalars"][CURRENT_ANTE_SCALAR_INDEX])})
                results = pool.step([(s, int(actions[i]), False, "") for i, s in enumerate(seeds)])
                done = 0
                for s in seeds:
                    res = results[s]
                    h = res.get("headroom")
                    if h is not None:
                        row = games[s]["rows"][-1]
                        games[s].setdefault("headroom", []).append((row["ante"], h))
                        if row["ante"] >= a.headroom_min_ante:
                            row["bonus"] = a.headroom_w * float(np.clip(np.log2(max(h, 1e-9)), 0.0,
                                                                        np.log2(a.headroom_cap)))
                    ev = res.get("enh")
                    if ev:
                        rows_s, gs = games[s]["rows"], games[s]
                        for k in ("glass", "steel"):
                            gs[f"{k}_log2"] = gs.get(f"{k}_log2", 0.0) + ev[k]
                            gs[f"{k}_hands"] = gs.get(f"{k}_hands", 0) + int(ev[f"{k}_n"] > 0)
                        rows_s[-1]["bonus"] += a.enh_w * (ev["glass"] + ev["steel"])
                        for step, kind, share in ev["credit"]:
                            rows_s[step]["bonus"] += a.enh_create_w * share
                            gs[f"made_{kind}"] = gs.get(f"made_{kind}", 0) + 1
                    if res["done"]:
                        g = games.pop(s)
                        obs.pop(s)
                        done += 1
                        if res["stalled"]:
                            stalled += 1
                        else:
                            g["won"], g["final_ante"] = res["won"], res["ante"]
                            finished.append(g)
                    else:
                        obs[s] = res["obs"]
                if done:
                    start(done)
            batch_games, finished = finished, []
            collect_s = time.time() - t0
            # ---------------- assemble
            rows = []
            for g in batch_games:
                adv = gae(np.array([r["value"] for r in g["rows"]], np.float32), g["won"], a.lam)
                to_go = 0.0
                for r in reversed(g["rows"]):
                    to_go = r["bonus"] + a.lam * to_go
                    r["bonus_to_go"] = to_go
                cls = terminal_outcome_class(won=g["won"], final_ante=max(1, g["final_ante"]))
                hold = is_holdout(g["seed"], a.holdout)
                for t, r in enumerate(g["rows"]):
                    r.update(adv=float(adv[t]), cls=cls, won=float(g["won"]), hold=hold, stake=g["stake"])
                    rows.append(r)
            by_ante = {}
            for r in rows:
                by_ante.setdefault(r["ante"], []).append(r["bonus_to_go"])
            base = {k: float(np.mean(v)) for k, v in by_ante.items()}
            for r in rows:
                r["adv"] += r["bonus_to_go"] - base[r["ante"]]
            advs = np.array([r["adv"] for r in rows], np.float32)
            mu, sd = advs.mean(), advs.std() + 1e-8
            for r in rows:
                r["nadv"] = float(np.clip((r["adv"] - mu) / sd, -4, 4))
            m = {"rollout/win_rate": float(np.mean([g["won"] for g in batch_games])),
                 "rollout/games": len(batch_games), "rollout/rows": len(rows), "rollout/stalled": stalled,
                 "rollout/final_ante": float(np.mean([g["final_ante"] for g in batch_games])),
                 "adv/raw_std": float(sd),
                 "headroom/bonus_per_game": float(np.mean([sum(r["bonus"] for r in g["rows"]) for g in batch_games]))}
            for k in ("glass_log2", "steel_log2", "glass_hands", "steel_hands", "made_glass", "made_steel"):
                m[f"enh/{k}_per_game"] = float(np.mean([g.get(k, 0) for g in batch_games]))
            hs = [h for g in batch_games for h in g.get("headroom", [])]
            for lo, hi in ((1, 3), (4, 5), (6, 7), (8, 8)):
                x = [v for an, v in hs if lo <= an <= hi]
                if x:
                    m[f"headroom/median_ante{lo}-{hi}"] = float(np.median(x))
                    m[f"headroom/ge3_ante{lo}-{hi}"] = float(np.mean(np.array(x) >= 3.0))
            for st, name in ((1, "white"), (a.green_stake, "green")):
                gs = [g for g in batch_games if g["stake"] == st]
                if gs:
                    m[f"rollout/win_rate_{name}"] = float(np.mean([g["won"] for g in gs]))
                    m[f"rollout/final_ante_{name}"] = float(np.mean([g["final_ante"] for g in gs]))
                    m[f"rollout/games_{name}"] = len(gs)
            hold_window.append([(r["value"], r["won"], r["ante"], r["stake"]) for r in rows if r["hold"]])
            del hold_window[:-10]
            hold = [h for u in hold_window for h in u]
            for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 8), (1, 8)):
                sel = [h for h in hold if lo <= h[2] <= hi]
                if len(sel) > 200:
                    p, y = np.array([h[0] for h in sel]), np.array([h[1] for h in sel])
                    brier = float(((p - y) ** 2).mean())
                    m[f"critic_holdout/brier_ante{lo}-{hi}"] = brier
                    m[f"critic_holdout/skill_ante{lo}-{hi}"] = 1 - brier / max(float(y.mean() * (1 - y.mean())), 1e-6)
                    m[f"critic_holdout/pred_minus_actual_ante{lo}-{hi}"] = float(p.mean() - y.mean())
            for st, name in ((1, "white"), (a.green_stake, "green")):
                sel = [h for h in hold if h[3] == st]
                if len(sel) > 200:
                    p, y = np.array([h[0] for h in sel]), np.array([h[1] for h in sel])
                    m[f"critic_holdout/pred_minus_actual_{name}"] = float(p.mean() - y.mean())
                    m[f"critic_holdout/skill_{name}"] = 1 - float(((p - y) ** 2).mean()) / max(float(y.mean() * (1 - y.mean())), 1e-6)
            # ---------------- optimise
            t1 = time.time()
            warm = update < a.warmup
            opt.param_groups[0]["lr"] = 0.0 if warm else a.lr
            opt.param_groups[1]["lr"] = a.value_lr
            agg = {k: [] for k in ("pg", "ref_kl", "nll", "clipfrac", "kl_behav")}
            base_kl, stopped = None, a.epochs
            for epoch in range(a.value_epochs if warm else a.epochs):
                order = np.random.permutation(len(rows))
                ep_kl, n_micro = [], 0
                opt.zero_grad(set_to_none=True)
                for c in range(0, len(order), a.micro):
                    mb = [rows[j] for j in order[c:c + a.micro]]
                    batch = collate([r["obs"] for r in mb], device)
                    temps = _policy_temperature_for_scalars(batch["scalars"], temp_cfg)
                    train = torch.tensor([not r["hold"] for r in mb], device=device)
                    if warm:
                        _, values = model(**{k: batch[k] for k in batch if k != "action_mask"}, critic_only=True)
                        loss = torch.zeros((), device=device)
                    else:
                        dist, values = _grammar_distribution(model, batch, temperature=temps)
                        acts = torch.tensor([r["action"] for r in mb], device=device)
                        lp = dist.log_prob(acts)
                        old = torch.tensor([r["logp"] for r in mb], device=device)
                        log_r = (old - lp).clamp(-20, 20)
                        ep_kl.append(float((log_r.exp() - 1 - log_r).mean()))
                        adv = torch.tensor([r["nadv"] for r in mb], device=device)
                        ratio = (lp - old).exp()
                        pg = -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                        with torch.no_grad():
                            rdist, _ = _grammar_distribution(ref, batch, temperature=temps)
                            rlp = rdist.log_prob(acts)
                        lr_ = (rlp - lp).clamp(-20, 20)
                        rk = (lr_.exp() - 1 - lr_).mean()
                        loss = pg + a.ref_kl * rk
                        agg["pg"].append(float(pg))
                        agg["ref_kl"].append(float(rk))
                        agg["clipfrac"].append(float(((ratio - 1).abs() > a.clip).float().mean()))
                    if train.any() and epoch < a.value_epochs:
                        cls = torch.tensor([r["cls"] for r in mb], device=device)
                        nll = outcome_nll(values["outcome_probabilities"][train], cls[train])
                        loss = loss + a.value_coeff * nll
                        agg["nll"].append(float(nll))
                    (loss / a.accum).backward()
                    n_micro += 1
                    if n_micro % a.accum == 0 or c + a.micro >= len(order):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                if ep_kl:
                    mean_kl = float(np.mean(ep_kl))
                    agg["kl_behav"].append(mean_kl)
                    if base_kl is None:
                        base_kl = mean_kl
                    elif mean_kl - base_kl > a.target_kl:
                        stopped = epoch + 1
                        break
            for k, v in agg.items():
                if v:
                    m[f"train/{k}"] = float(np.mean(v))
            m["train/epochs"] = stopped
            m["train/policy_frozen"] = int(warm)
            update += 1
            m["time/collect_s"], m["time/optimise_s"] = collect_s, time.time() - t1
            for k, v in m.items():
                writer.add_scalar(k, v, update)
            writer.flush()
            with (a.out / "log.jsonl").open("a") as f:
                f.write(json.dumps({"update": update, **m}) + "\n")
            print(f"u{update} win {m['rollout/win_rate']:.3f} white {m.get('rollout/win_rate_white', float('nan')):.3f} "
                  f"green {m.get('rollout/win_rate_green', float('nan')):.3f} games {len(batch_games)} "
                  f"headroom a4-5/6-7/8 {m.get('headroom/median_ante4-5', float('nan')):.2f}/"
                  f"{m.get('headroom/median_ante6-7', float('nan')):.2f}/{m.get('headroom/median_ante8-8', float('nan')):.2f} "
                  f"bonus {m['headroom/bonus_per_game']:.3f} "
                  f"glass made/hands/log2 {m['enh/made_glass_per_game']:.2f}/{m['enh/glass_hands_per_game']:.1f}/{m['enh/glass_log2_per_game']:.1f} "
                  f"steel {m['enh/made_steel_per_game']:.2f}/{m['enh/steel_hands_per_game']:.1f}/{m['enh/steel_log2_per_game']:.1f} "
                  f"bias w/g {m.get('critic_holdout/pred_minus_actual_white', float('nan')):+.3f}/"
                  f"{m.get('critic_holdout/pred_minus_actual_green', float('nan')):+.3f} "
                  f"skill12 {m.get('critic_holdout/skill_ante1-2', float('nan')):+.3f} "
                  f"skill all {m.get('critic_holdout/skill_ante1-8', float('nan')):+.3f} "
                  f"bias {m.get('critic_holdout/pred_minus_actual_ante1-8', float('nan')):+.3f} "
                  f"refkl {m.get('train/ref_kl', float('nan')):.4f} clip {m.get('train/clipfrac', float('nan')):.3f} "
                  f"collect {collect_s:.0f}s total {time.time() - t0:.0f}s", flush=True)
            if update % a.ckpt_every == 0 or update == a.warmup:
                save(update)
    finally:
        save(f"{update}_last")
        pool.close()
        writer.close()


if __name__ == "__main__":
    main()
