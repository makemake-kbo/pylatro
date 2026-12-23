"""Refit the critic of a frozen PPO checkpoint on Monte Carlo outcomes of its own greedy play.

usage: critic_ft.py collect OUT --ckpt CKPT [--games 3000] [--seed-start 4000000] [--workers 14]
       critic_ft.py fit OUT --ckpt CKPT [--holdout 0.15] [--epochs 30] [--lr 1e-4]

collect: the checkpoint plays greedily on all 15 decks (white stake, win ante 8). At every decision we
store the trunk's pooled features (the value head's only input, so the encoder and policy stay frozen and
untouched), current/win ante, the old critic's win_prob and expected_return, and the env reward. Each game
writes OUT/games/<seed>.npz with its final outcome.

fit: trains only value_head parameters from the checkpoint's values on held-in games: terminal-outcome NLL
on the hazard tower plus the residual Huber on the gamma-discounted return-to-go (what PPO regresses).
Reports calibration on held-out games before/after (overall and by ante) and writes OUT/critic_ft.pt, a
copy of the checkpoint with only the value head replaced.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")
G: dict = {}


def _init(ckpt):
    torch.set_num_threads(1)
    from pylatro import load_game_data
    from pylatro_agent.reward import RewardConfig
    from pylatro_agent.vocab import build_vocab
    from pylatro_agent.watch import _load_model

    G["data"] = load_game_data()
    G["vocab"] = build_vocab(G["data"])
    G["model"], _ = _load_model(ckpt, G["vocab"], torch.device("cpu"))
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    G["reward"] = RewardConfig(**payload["reward_config"])
    G["captured"] = None

    def hook(_module, args, kwargs):
        x, padding_mask = args[0], args[1]
        mask = padding_mask.unsqueeze(-1).to(x.dtype)
        G["captured"] = ((x * mask).sum(1) / mask.sum(1).clamp(min=1)).squeeze(0).numpy().astype(np.float16)

    G["model"].value_head.register_forward_pre_hook(hook, with_kwargs=True)


def _play(seed):
    from pylatro_agent.env import BalatroEnv
    from pylatro_agent.training.ppo_observations import _single_obs_to_batch
    from pylatro_agent.training.ppo_policy import _grammar_distribution

    deck = DECKS[seed % len(DECKS)]
    env = BalatroEnv(seed=seed, stake=1, deck_key=deck, max_steps=2000, reward_config=G["reward"],
                     data=G["data"], vocab=G["vocab"], win_ante=8, enable_teacher=False)
    obs, info = env.reset()
    feats, cur, win, wp, er, rew = [], [], [], [], [], []
    done = truncated = False
    with torch.inference_mode():
        while not done:
            batch = _single_obs_to_batch(obs, "cpu")
            dist, values = _grammar_distribution(G["model"], batch, temperature=1.0)
            feats.append(G["captured"])
            cur.append(int(info.get("ante", 1)))
            wp.append(float(values["win_prob"][0]))
            er.append(float(values["expected_return"][0]))
            obs, reward, terminated, truncated, info = env.step(dist.mode().item())
            rew.append(float(reward))
            done = terminated or truncated
    return dict(seed=seed, deck=deck, feats=np.stack(feats), cur_ante=np.array(cur, np.int8),
                win_prob=np.array(wp, np.float32), exp_return=np.array(er, np.float32),
                reward=np.array(rew, np.float32), won=bool(info.get("won", False)),
                final_ante=int(info.get("ante", 1)), stalled=bool(truncated and not info.get("won", False)))


def collect(a):
    games = a.out / "games"
    games.mkdir(parents=True, exist_ok=True)
    from pylatro_agent.transfer import CONFIRMATION_SEEDS, DEVELOPMENT_SEEDS
    banned = set(DEVELOPMENT_SEEDS) | set(CONFIRMATION_SEEDS)
    seeds = [s for s in range(a.seed_start, a.seed_start + a.games) if s not in banned
             and not (games / f"{s}.npz").exists()]
    started, n = time.time(), 0
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.ckpt,)) as ex:
        for fut in as_completed([ex.submit(_play, s) for s in seeds]):
            g = fut.result()
            np.savez(games / f"{g['seed']}.npz", **{k: v for k, v in g.items()})
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(seeds)} games, {time.time() - started:.0f}s", flush=True)


# ---------------------------------------------------------------------------


def _load(out, gamma):
    from pylatro_agent.survival import terminal_outcome_class
    rows = []
    for p in sorted((out / "games").glob("*.npz")):
        g = np.load(p)
        if bool(g["stalled"]):
            continue
        r = g["reward"].astype(np.float64)
        ret = np.zeros_like(r)
        acc = 0.0
        for t in range(len(r) - 1, -1, -1):
            acc = r[t] + gamma * acc
            ret[t] = acc
        cls = terminal_outcome_class(won=bool(g["won"]), final_ante=int(g["final_ante"]))
        rows.append(dict(seed=int(g["seed"]), feats=g["feats"].astype(np.float32), cur=g["cur_ante"].astype(np.float32),
                         ret=ret.astype(np.float32), cls=cls, won=bool(g["won"]),
                         wp_old=g["win_prob"], er_old=g["exp_return"]))
    return rows


def _cat(rows):
    T = lambda k: torch.from_numpy(np.concatenate([r[k] for r in rows]))
    n = [len(r["cur"]) for r in rows]
    return dict(feats=T("feats"), cur=T("cur").clamp(1, 8), ret=T("ret"),
                cls=torch.from_numpy(np.repeat([r["cls"] for r in rows], n)),
                won=torch.from_numpy(np.repeat([float(r["won"]) for r in rows], n)).float(),
                wp_old=T("wp_old"), er_old=T("er_old"))


def _head_forward(head, feats, cur):
    """ValueHead.forward on already-pooled features (identical maths, no re-pooling)."""
    from pylatro_agent.survival import hazard_outcome_probabilities
    hazards = torch.sigmoid(head.ante_survival(head.outcome_proj(feats)))
    win = torch.full_like(cur, 8.0)
    probs = hazard_outcome_probabilities(hazards, cur, win)
    util = head._terminal_utilities[7].to(probs.dtype)
    terminal = (probs * util).sum(-1)
    residual = head.return_residual(head.pool_proj(feats)).squeeze(-1)
    return probs, terminal, residual


def _report(name, wp, er, d):
    won, ret = d["won"], d["ret"]
    eps = 1e-6
    nll = -(won * wp.clamp(eps, 1).log() + (1 - won) * (1 - wp).clamp(eps, 1).log()).mean()
    brier = ((wp - won) ** 2).mean()
    mse = ((er - ret) ** 2).mean()
    print(f"\n[{name}] win NLL {nll:.4f}  Brier {brier:.4f}  mean pred {wp.mean():.3f} vs actual {won.mean():.3f}  "
          f"return MSE {mse:.3f}")
    print("  ante  rows   pred  actual  |  bins of predicted win_prob: pred/actual (n)")
    for ante in range(1, 9):
        m = d["cur"] == ante
        if m.sum() == 0:
            continue
        bins = []
        for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
            b = m & (wp >= lo) & (wp < lo + 0.2 + (1e-6 if lo == 0.8 else 0))
            if b.sum() >= 200:
                bins.append(f"{wp[b].mean():.2f}/{won[b].mean():.2f}({int(b.sum())})")
        print(f"  {ante:4d} {int(m.sum()):6d}  {wp[m].mean():.3f}  {won[m].mean():.3f}  |  " + "  ".join(bins))


def fit(a):
    from pylatro_agent.reward import RewardConfig
    from pylatro_agent.value_head import ValueHead
    payload = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    gamma = RewardConfig(**payload["reward_config"]).gamma
    cfg = payload["agent_config"]
    rows = _load(a.out, gamma)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(rows))
    n_hold = int(len(rows) * a.holdout)
    hold, train = _cat([rows[i] for i in order[:n_hold]]), _cat([rows[i] for i in order[n_hold:]])
    print(f"{len(rows)} games ({n_hold} held out), {len(train['cur'])} train rows, {len(hold['cur'])} held-out rows, "
          f"train win rate {np.mean([rows[i]['won'] for i in order[n_hold:]]):.3f}")

    head = ValueHead(cfg["d_model"], win_only=cfg["win_only_value"], return_value_mode=cfg["return_value_mode"])
    prefix = "value_head."
    head.load_state_dict({k[len(prefix):]: v for k, v in payload["state_dict"].items() if k.startswith(prefix)})

    def evaluate(tag):
        head.eval()
        with torch.no_grad():
            probs, terminal, residual = _head_forward(head, hold["feats"], hold["cur"])
        _report(tag, probs[:, -1], terminal + residual, hold)
        nll = -probs.gather(1, hold["cls"].long().reshape(-1, 1)).clamp_min(1e-7).log().mean()
        return float(nll)

    _report("old critic, live values (sanity)", hold["wp_old"], hold["er_old"], hold)
    best = evaluate("old critic, recomputed")
    best_state = {k: v.clone() for k, v in head.state_dict().items()}
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    from pylatro_agent.value_head import outcome_nll
    n = len(train["cur"])
    bad = 0
    for epoch in range(a.epochs):
        head.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, a.batch):
            idx = perm[i:i + a.batch]
            probs, terminal, residual = _head_forward(head, train["feats"][idx], train["cur"][idx])
            loss = outcome_nll(probs, train["cls"][idx]) + torch.nn.functional.huber_loss(
                residual, train["ret"][idx] - terminal.detach(), delta=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            probs, _, _ = _head_forward(head, hold["feats"], hold["cur"])
            h = float(-probs.gather(1, hold["cls"].long().reshape(-1, 1)).clamp_min(1e-7).log().mean())
        print(f"epoch {epoch + 1}: train loss {tot / n:.4f}  held-out outcome NLL {h:.4f}", flush=True)
        if h < best - 1e-4:
            best, bad = h, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    head.load_state_dict(best_state)
    evaluate("refit critic")
    sd = dict(payload["state_dict"])
    for k, v in head.state_dict().items():
        sd[prefix + k] = v
    payload["state_dict"] = sd
    payload["critic_ft"] = dict(source=str(a.ckpt), games=len(rows), holdout=n_hold, heldout_outcome_nll=best)
    torch.save(payload, a.out / "critic_ft.pt")
    print(f"\nwrote {a.out / 'critic_ft.pt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("collect", "fit"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--seed-start", type=int, default=4_000_000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1024)
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else fit(a)


if __name__ == "__main__":
    sys.exit(main())
