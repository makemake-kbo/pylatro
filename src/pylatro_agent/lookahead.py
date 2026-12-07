"""Look-ahead play: the policy searches its own hand decisions in sampled worlds.

At a play/discard decision where the policy is unsure, its most probable
candidates are each played in the same sampled worlds (the draw order,
face-down cards and run RNG are resampled, everything visible is kept). The
policy then plays greedily to the end of the blind, and the value head's win
probability scores the position it reaches. The search departs from the greedy
action only when the paired difference clears a significance margin.

Only the model proposes, continues and evaluates; there is no heuristic.
"""

from __future__ import annotations

import hashlib
import random
from copy import deepcopy
from dataclasses import dataclass, field, fields

import numpy as np
import torch

from .action_grammar import ActionGrammarDistribution, ActionGrammarOutput
from .constants import SubPhase
from .training.ppo_observations import _obs_dicts_to_batch
from .training.ppo_policy import _grammar_distribution


@dataclass(frozen=True)
class LookaheadConfig:
    worlds: int = 16
    candidates: int = 4
    min_prob: float = 0.02
    # Search only where the greedy action's probability is below this.
    confident: float = 0.9
    # Switch only when the paired gain exceeds this many standard errors.
    margin_se: float = 2.0
    max_steps: int = 40


@dataclass
class SearchRecord:
    greedy: int
    chosen: int
    candidates: list[int] = field(default_factory=list)
    probs: list[float] = field(default_factory=list)
    mean_values: list[float] = field(default_factory=list)
    gains: list[float] = field(default_factory=list)
    z: list[float] = field(default_factory=list)


class Lookahead:
    def __init__(self, model, device, config: LookaheadConfig | None = None, *, search_model=None,
                 search_device=None):
        """``search_model`` (e.g. a GPU copy) runs the batched world play-outs; ``model`` the single real decisions."""
        self.model = model
        self.device = device
        self.search_model = search_model or model
        self.search_device = search_device or device
        self.config = config or LookaheadConfig()

    @torch.inference_mode()
    def evaluate(self, observations, *, search=False):
        model, device = (self.search_model, self.search_device) if search else (self.model, self.device)
        batch = _obs_dicts_to_batch(observations, device)
        dist, value = _grammar_distribution(model, batch)
        return dist, value["win_prob"].float().cpu().numpy()

    def act(self, env, obs, tag: str):
        """Return (action, SearchRecord or None) for the real game in ``env``."""
        dist, _ = self.evaluate([obs])
        greedy = int(dist.mode()[0])
        if env._sub_phase != SubPhase.CHOOSE_ACTION:
            return greedy, None
        actions, probs = action_probabilities(dist, 0)
        order = np.argsort(-probs)
        greedy_prob = float(probs[actions == greedy][0])
        if greedy_prob >= self.config.confident:
            return greedy, None
        candidates = [greedy] + [
            int(actions[i]) for i in order if int(actions[i]) != greedy and probs[i] >= self.config.min_prob
        ][: self.config.candidates - 1]
        if len(candidates) < 2:
            return greedy, None
        values = self.rollout_values(env, candidates, tag)
        gains = values[1:] - values[0]
        mean = gains.mean(axis=1)
        se = gains.std(axis=1, ddof=1) / np.sqrt(values.shape[1])
        z = np.where(se > 0, mean / np.where(se > 0, se, 1), np.where(mean > 0, np.inf, 0.0))
        best = int(np.argmax(mean))
        chosen = candidates[best + 1] if mean[best] > 0 and z[best] > self.config.margin_se else greedy
        record = SearchRecord(
            greedy=greedy,
            chosen=chosen,
            candidates=candidates,
            probs=[float(probs[actions == a][0]) for a in candidates],
            mean_values=values.mean(axis=1).tolist(),
            gains=mean.tolist(),
            z=[float(x) for x in z],
        )
        return chosen, record

    def rollout_values(self, env, candidates, tag):
        """Value of each candidate in each sampled world, shape (candidates, worlds)."""
        values = np.zeros((len(candidates), self.config.worlds))
        live = []  # (candidate index, world index, env, obs)
        for w in range(self.config.worlds):
            world = clone_env(env)
            resample_hidden(world, f"{tag}/{w}")
            for c, action in enumerate(candidates):
                sim = clone_env(world)
                obs, _reward, terminated, truncated, info = sim.step(action)
                if terminated or truncated:
                    values[c, w] = float(bool(info.get("won")))
                else:
                    live.append((c, w, sim, obs))
        steps = 0
        while live:
            dist, win_prob = self.evaluate([obs for *_, obs in live], search=True)
            actions = dist.mode().cpu().numpy()
            still = []
            for i, (c, w, sim, _obs) in enumerate(live):
                # Leaf: the blind is over (or the cap is reached); the critic scores it.
                if sim._sub_phase != SubPhase.CHOOSE_ACTION or steps >= self.config.max_steps:
                    values[c, w] = win_prob[i]
                    continue
                obs, _reward, terminated, truncated, info = sim.step(int(actions[i]))
                if terminated or truncated:
                    values[c, w] = float(bool(info.get("won")))
                else:
                    still.append((c, w, sim, obs))
            live = still
            steps += 1
        return values


def action_probabilities(dist: ActionGrammarDistribution, row: int):
    """Exact probabilities of every legal action of one batch row."""
    actions = torch.nonzero(dist.action_mask[row]).squeeze(-1)
    n = len(actions)
    out = dist.output
    expanded = ActionGrammarOutput(
        **{
            f.name: (None if getattr(out, f.name) is None else getattr(out, f.name)[row : row + 1].expand(
                n, *getattr(out, f.name).shape[1:]
            ))
            for f in fields(ActionGrammarOutput)
        }
    )
    temperature = dist.temperature
    if isinstance(temperature, torch.Tensor):
        temperature = temperature[row : row + 1].expand(n)
    expanded_dist = ActionGrammarDistribution(
        expanded,
        dist.action_mask[row : row + 1].expand(n, -1).float(),
        temperature=temperature,
        tokens=None if dist.tokens is None else dist.tokens[row : row + 1].expand(n, *dist.tokens.shape[1:]),
        hand_ar_mixture_eps=dist.hand_ar_mixture_eps,
    )
    probs = expanded_dist.log_prob(actions).exp().float().cpu().numpy()
    return actions.cpu().numpy(), probs


def clone_env(env):
    """Deep-copy a game environment, sharing its read-only data and tokenizer."""
    shared = [env._data, env._vocab, env._tokenizer, env._reward_config, env.observation_space, env.action_space]
    return deepcopy(env, {id(obj): obj for obj in shared})


def resample_hidden(env, tag: str):
    """Resample what the player cannot see: draw order, face-down hand cards, and future RNG."""
    from pylatro.rng import pseudohash

    state = env.state
    rng = random.Random(int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little"))
    hidden_slots = [i for i, card in enumerate(state.hand_cards) if card.face_down]
    pool = [state.hand_cards[i] for i in hidden_slots] + list(state.draw_pile)
    rng.shuffle(pool)
    for i in hidden_slots:
        card = pool.pop()
        card.face_down = True
        state.hand_cards[i] = card
    for card in pool:
        card.face_down = False
    state.draw_pile = pool
    p = state.pseudorandom
    p.seed = f"{p.seed}#{tag}"
    p.hashed_seed = pseudohash(p.seed)
