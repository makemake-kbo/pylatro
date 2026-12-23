"""v24: a proper critic on complete games that dictates shop decisions through afterstates.

Pieces shared by the trainer and the probes:

- AttnCritic: a learned query attends over the trunk's token outputs (plus the mean pool) and predicts
  per-Ante death hazards; win_prob is the probability of clearing Ante 8 from the current Ante.
- forward(): one trunk pass that yields the policy distribution and/or the critic outputs.
- EnvPool: CPU workers that own whole games. At shop and booster-pack decisions a worker also builds
  the afterstate of every legal action (on a clone whose hidden information and RNG are resampled, so a
  reroll or a pack shows a fresh sample rather than the real future). Actions whose afterstate differs
  between two resamples are random; they get --chance-samples resamples, averaged by the critic.
- shop_target(): pi*(a) ∝ pi_old(a) exp(Q(a)/beta), with beta chosen per decision so that
  KL(pi* || pi_old) = eps (MPO-style trust region): the critic only moves a decision as far as its
  value gaps justify, and where the gaps are flat the policy's own preference stands.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import random
import traceback
from contextlib import suppress
from copy import deepcopy
from dataclasses import fields
from multiprocessing.connection import wait

import numpy as np
import torch
import torch.nn as nn

from pylatro_agent.action_grammar import ActionGrammarDistribution, ActionGrammarOutput
from pylatro_agent.action import ActionType, decode_action
from pylatro_agent.constants import CURRENT_ANTE_SCALAR_INDEX, HISTORY_ROUNDS, HISTORY_START, NUM_ACTIONS, SubPhase
from pylatro_agent.survival import hazard_outcome_probabilities

DECKS = ("b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,"
         "b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic").split(",")
SHOP_PHASES = ("shop", "booster_pack")
HISTORY_KEYS = ("history_events", "history_event_features", "history_cards", "history_card_mask",
                "history_jokers", "history_joker_mask", "history_event_mask", "history_omitted")


# --------------------------------------------------------------------------- critic


class AttnCritic(nn.Module):
    def __init__(self, d_model: int = 384, n_heads: int = 8, max_ante: int = 8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(2 * d_model)
        self.mlp = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(0.1))
        self.hazard = nn.Linear(d_model, max_ante)
        nn.init.zeros_(self.hazard.weight)
        nn.init.constant_(self.hazard.bias, 2.5)  # survival per Ante ~0.92 -> P(win) ~0.5

    def forward(self, x, attention_mask, scalars):
        pad = attention_mask == 0
        q = self.query.expand(x.shape[0], -1, -1)
        attended, _ = self.attn(q, x, x, key_padding_mask=pad, need_weights=False)
        keep = (~pad).unsqueeze(-1).to(x.dtype)
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        h = self.mlp(self.norm(torch.cat([attended.squeeze(1), pooled], -1)))
        survival = torch.sigmoid(self.hazard(h))  # per-Ante conditional survival
        cur = scalars[:, CURRENT_ANTE_SCALAR_INDEX].round().clamp(1, 8)
        probs = hazard_outcome_probabilities(survival, cur, torch.full_like(cur, 8.0))
        return {"outcome_probabilities": probs, "win_prob": probs[:, -1]}


def trunk(model, batch):
    attention_mask = batch["attention_mask"]
    if "history_round_mask" in batch:
        attention_mask = attention_mask.clone()
        attention_mask[:, HISTORY_START: HISTORY_START + HISTORY_ROUNDS] = batch["history_round_mask"]
    x = model.embedding(batch["tokens"], batch["token_types"], batch["scalars"], *(batch[k] for k in HISTORY_KEYS))
    return model.backbone(x, padding_mask=(attention_mask == 0)), attention_mask


def forward(model, critic, batch, temperature=1.0, policy=True, critic_grad_to_trunk=False):
    """Return (distribution or None, critic outputs or None, trunk output)."""
    x, attention_mask = trunk(model, batch)
    dist = None
    if policy:
        out = model.action_grammar_head(x, attention_mask, batch["tokens"], batch["token_types"], batch["scalars"])
        dist = ActionGrammarDistribution(out, batch["action_mask"], temperature=temperature, tokens=batch["tokens"],
                                         hand_ar_mixture_eps=model.config.hand_ar_mixture_eps)
    values = None
    if critic is not None:
        values = critic(x if critic_grad_to_trunk else x.detach(), attention_mask, batch["scalars"])
    return dist, values, x


def expanded_log_probs(dist: ActionGrammarDistribution, rows: torch.Tensor, actions: torch.Tensor):
    """log pi(action | row) for arbitrary (row, action) pairs, with gradients."""
    out = dist.output
    expanded = ActionGrammarOutput(**{
        f.name: (None if getattr(out, f.name) is None else getattr(out, f.name).index_select(0, rows))
        for f in fields(ActionGrammarOutput)})
    temperature = dist.temperature
    if isinstance(temperature, torch.Tensor):
        temperature = temperature.index_select(0, rows)
    sub = ActionGrammarDistribution(expanded, dist.action_mask.index_select(0, rows), temperature=temperature,
                                    tokens=None if dist.tokens is None else dist.tokens.index_select(0, rows),
                                    hand_ar_mixture_eps=dist.hand_ar_mixture_eps)
    return sub.log_prob(actions)


def shop_target(logp_old: np.ndarray, q: np.ndarray, eps: float, beta_min: float = 1e-3, beta_max: float = 10.0):
    """pi* ∝ pi_old exp(q/beta), beta set so KL(pi*||pi_old) <= eps (bisection on log beta)."""
    p_old = np.exp(logp_old - logp_old.max())
    p_old /= p_old.sum()
    adv = q - (p_old * q).sum()

    def tgt(beta):
        z = np.log(p_old + 1e-12) + adv / beta
        p = np.exp(z - z.max())
        return p / p.sum()

    def kl(p):
        return float((p * (np.log(p + 1e-12) - np.log(p_old + 1e-12))).sum())

    if np.ptp(q) < 1e-9 or kl(tgt(beta_min)) <= eps:
        beta = beta_min if np.ptp(q) >= 1e-9 else beta_max
        return tgt(beta), beta
    lo, hi = np.log(beta_min), np.log(beta_max)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if kl(tgt(np.exp(mid))) > eps:
            lo = mid
        else:
            hi = mid
    beta = float(np.exp(hi))
    return tgt(beta), beta


# --------------------------------------------------------------------------- environments


def pack(obs):
    return {**obs, "action_mask": np.packbits(obs["action_mask"])}


def unpack(obs):
    return {**obs, "action_mask": np.unpackbits(obs["action_mask"], count=NUM_ACTIONS).view(np.int8)}


def clone_env(env):
    shared = [env._data, env._vocab, env._tokenizer, env._reward_config, env.observation_space, env.action_space]
    return deepcopy(env, {id(obj): obj for obj in shared})


def resample_hidden(env, tag: str):
    from pylatro.rng import pseudohash

    state = env.state
    rng = random.Random(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little"))
    hidden = [i for i, card in enumerate(state.hand_cards) if card.face_down]
    pool = [state.hand_cards[i] for i in hidden] + list(state.draw_pile)
    rng.shuffle(pool)
    for i in hidden:
        card = pool.pop()
        card.face_down = True
        state.hand_cards[i] = card
    for card in pool:
        card.face_down = False
    state.draw_pile = pool
    p = state.pseudorandom
    p.seed = f"{p.seed}#{tag}"
    p.hashed_seed = pseudohash(p.seed)


def _same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in ("tokens", "scalars", "attention_mask"))


def afterstates(env, tag: str, chance_samples: int):
    """[(action, [packed obs or ('terminal', won)])] for every legal action of a shop/pack decision."""
    legal = np.flatnonzero(env.action_masks())
    result = []
    for a in legal:
        a = int(a)
        samples = []
        for k in range(chance_samples):
            sim = clone_env(env)
            resample_hidden(sim, f"{tag}/{a}/{k}")
            obs, _r, terminated, truncated, info = sim.step(a)
            if terminated or truncated:
                samples.append(("terminal", bool(info.get("won", False)) and not truncated))
            else:
                samples.append(obs)
            if k == 1 and not isinstance(samples[0], tuple) and not isinstance(samples[1], tuple) \
                    and _same(samples[0], samples[1]):
                samples = samples[:1]
                break
        result.append((a, [s if isinstance(s, tuple) else pack(s) for s in samples]))
    return result


def stake_for_seed(seed: int, alt_frac: float, alt_stake: int) -> int:
    """Stake 1 unless the seed's hash (independent of the deck and holdout hashes) picks the alternate stake."""
    return alt_stake if ((seed * 2246822519 + 374761393) % 2**32) / 2**32 < alt_frac else 1


class _Games:
    def __init__(self, kwargs):
        from pylatro import load_game_data
        from pylatro_agent.env import BalatroEnv
        from pylatro_agent.reward import RewardConfig
        from pylatro_agent.vocab import build_vocab

        self.data = load_game_data()
        self.vocab = build_vocab(self.data)
        self.cls = BalatroEnv
        self.reward = RewardConfig(objective="milestone")
        self.max_steps = kwargs.get("max_steps", 32)
        self.chance_samples = kwargs.get("chance_samples", 4)
        self.alt_frac = kwargs.get("alt_stake_frac", 0.0)
        self.alt_stake = kwargs.get("alt_stake", 3)
        self.envs = {}
        self.rounds = {}
        # v28: Glass/Steel events (off unless track_enhancements)
        self.track_enh = kwargs.get("track_enhancements", False)
        self.nstep, self.made = {}, {}

    def reset(self, seeds):
        out = []
        for seed in seeds:
            env = self.cls(seed=seed, stake=stake_for_seed(seed, self.alt_frac, self.alt_stake), deck_key=DECKS[seed % len(DECKS)], max_steps=self.max_steps,
                           reward_config=self.reward, data=self.data, vocab=self.vocab, win_ante=8,
                           enable_teacher=False)
            obs, _ = env.reset(seed=seed)
            self.envs[seed] = env
            if self.track_enh:
                self._wrap_play(env)
                self.nstep[seed], self.made[seed] = 0, {}
            out.append((seed, pack(obs), str(env._sub_phase)))
        return out

    def step(self, requests):
        """requests: [(seed, action, want_afterstates, tag)] -> per seed (afters, obs, done, won, stalled, ante, phase)."""
        out = []
        for seed, action, want, tag in requests:
            env = self.envs[seed]
            afters = afterstates(env, tag, self.chance_samples) if want else None
            ctrl, st = env._controller, env.state
            is_play = decode_action(int(action)).action_type == ActionType.PLAY_SUBSET
            if is_play:
                score0, target, blind = float(ctrl.round_score), float(ctrl.blind_target()), st.blind_on_deck
                rnd = self.rounds.setdefault(seed, {})
                if rnd.get("key") != (int(st.round_resets.ante), blind):  # first hand of this blind
                    rnd.update(key=(int(st.round_resets.ante), blind), best=0.0,
                               hands=int(st.current_round.hands_left) + int(st.current_round.hands_played))
            if self.track_enh:
                keys0 = {c.reward_uid: c.center_key for c in st.deck_cards}
                vessel = (is_play and st.blind_on_deck == "Boss"
                          and st.round_resets.blind_choices.get("Boss") == "bl_final_vessel")
                env._last_play = None
            obs, _r, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            res = dict(afters=afters, obs=None if done else pack(obs), done=done,
                       won=bool(info.get("won", False)) and terminated, stalled=bool(truncated and not terminated),
                       ante=int(info.get("ante", 1)), phase=str(env._sub_phase), headroom=None, enh=None)
            if self.track_enh:
                res["enh"] = self._enh_events(seed, env, keys0, vessel)
            if is_play:
                # Headroom of a cleared Boss: best single hand x hands available / target (>= 1 means the
                # best hand repeated would clear it; Violet Vessel needs ~3x what a normal Ante-8 boss does).
                hand = max(float(ctrl.round_score) - score0, 0.0) if ctrl.round_score >= score0 else 0.0
                rnd["best"] = max(rnd["best"], hand)
                if blind == "Boss" and target > 0 and score0 + hand >= target:
                    res["headroom"] = rnd["best"] * max(rnd["hands"], 1) / target
            if done:
                self.rounds.pop(seed, None)
                self.nstep.pop(seed, None)
                self.made.pop(seed, None)
            if done:
                env.close()
                del self.envs[seed]
            out.append((seed, res))
        return out


    @staticmethod
    def _contrib(state, indices, glass_ids=(), steel_ids=()):
        """log2(score / score with the given live cards' enhancement removed) for the Glass and the Steel set,
        each exactly re-scored on an isolated copy (copy_for_scoring keeps hand order)."""
        import math

        from pylatro.flow import play_cards
        from pylatro_agent.heuristic_simulation import copy_for_scoring

        def score(ids):
            t = copy_for_scoring(state)
            for i, c in enumerate(state.hand_cards):
                if id(c) in ids:
                    t.hand_cards[i].center_key = "c_base"
            return max(float(play_cards(t, list(indices)).score.total), 1.0)

        full = score(set())
        return tuple(max(math.log2(full / score(set(ids))), 0.0) if ids else 0.0 for ids in (glass_ids, steel_ids))

    @classmethod
    def _wrap_play(cls, env):
        ctrl = env._controller
        orig = ctrl.play_selected

        def play(indices):
            st = env.state
            sel = set(indices)
            glass = [id(c) for i, c in enumerate(st.hand_cards) if i in sel and c.center_key == "m_glass"]
            steel = [id(c) for i, c in enumerate(st.hand_cards) if i not in sel and c.center_key == "m_steel"]
            env._last_contrib = cls._contrib(st, sorted(indices), glass, steel) if (glass or steel) else (0.0, 0.0)
            r = orig(indices)
            env._last_play = r
            return r

        ctrl.play_selected = play
        env._last_play = None

    def _enh_events(self, seed, env, keys0, vessel):
        """Glass/Steel events of this step. glass/steel = log2 of the score this hand owes to its scored Glass /
        held Steel (exact re-score without them). Cards that became Glass/Steel are remembered with the step that
        made them; on the card's first contributing hand that step is credited the card's share of the
        contribution: credit=[(step, kind, log2 share)]."""
        step = self.nstep[seed]
        self.nstep[seed] = step + 1
        made = self.made[seed]
        for c in env.state.deck_cards:
            if c.center_key in ("m_glass", "m_steel") and keys0.get(c.reward_uid) != c.center_key:
                made[c.reward_uid] = (c.center_key, step)
        ev = dict(glass=0.0, steel=0.0, glass_n=0, steel_n=0, credit=[])
        r = getattr(env, "_last_play", None)
        if r is None:
            return ev
        ev["glass"], ev["steel"] = env._last_contrib
        g = [c for c in r.score.scoring_cards if c.center_key == "m_glass" and not c.debuff]
        st = [c for c in r.score.held_cards if c.center_key == "m_steel" and not c.debuff]
        ev["glass_n"], ev["steel_n"] = len(g), len(st)
        for cards, kind, key, tot in ((g, "glass", "m_glass", ev["glass"]), (st, "steel", "m_steel", ev["steel"])):
            if not cards or tot <= 0:
                continue
            for c in cards:
                if made.get(c.reward_uid, ("", None))[0] == key:
                    ev["credit"].append((made.pop(c.reward_uid)[1], kind, tot / len(cards)))
        return ev


def _worker(conn):
    torch.set_num_threads(1)
    games = _Games(conn.recv())
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                return
            conn.send((True, getattr(games, cmd)(payload)))
    except EOFError:
        pass
    except BaseException:
        with suppress(BrokenPipeError, EOFError, OSError):
            conn.send((False, traceback.format_exc()))


class EnvPool:
    def __init__(self, workers: int, **kwargs):
        ctx = mp.get_context("spawn")
        self.conns, self.procs, self.owner = [], [], {}
        for _ in range(workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child,), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        for c in self.conns:
            c.send(kwargs)
        self.load = [0] * workers

    def _recv(self, i):
        ready = wait([self.conns[i], self.procs[i].sentinel])
        if self.conns[i] not in ready:
            raise RuntimeError(f"worker {i} died")
        ok, res = self.conns[i].recv()
        if not ok:
            raise RuntimeError(f"worker {i} failed:\n{res}")
        return res

    def reset(self, seeds):
        shards = [[] for _ in self.conns]
        for s in seeds:
            i = min(range(len(self.load)), key=self.load.__getitem__)
            self.load[i] += 1
            self.owner[s] = i
            shards[i].append(s)
        for i, sh in enumerate(shards):
            if sh:
                self.conns[i].send(("reset", sh))
        out = {}
        for i, sh in enumerate(shards):
            if sh:
                for seed, obs, phase in self._recv(i):
                    out[seed] = (unpack(obs), phase)
        return out

    def step(self, requests):
        shards = [[] for _ in self.conns]
        for r in requests:
            shards[self.owner[r[0]]].append(r)
        for i, sh in enumerate(shards):
            if sh:
                self.conns[i].send(("step", sh))
        out = {}
        for i, sh in enumerate(shards):
            if sh:
                for seed, res in self._recv(i):
                    if res["obs"] is not None:
                        res["obs"] = unpack(res["obs"])
                    if res["afters"] is not None:
                        res["afters"] = [(a, [s if isinstance(s, tuple) else unpack(s) for s in ss])
                                         for a, ss in res["afters"]]
                    if res["done"]:
                        self.load[i] -= 1
                        del self.owner[seed]
                    out[seed] = res
        return out

    def close(self):
        for c in self.conns:
            with suppress(BrokenPipeError, EOFError, OSError):
                c.send(("close", None))
        for p in self.procs:
            p.join(timeout=2)
            if p.is_alive():
                p.kill()
