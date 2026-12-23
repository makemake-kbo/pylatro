"""v21: forward-looking targets, hidden information, offered enhancements and policy-chosen pack targets."""

import math
from itertools import permutations
from random import Random

import numpy as np
import pytest

from pylatro import add_joker, create_run_state, load_game_data, start_blind
from pylatro.models import PackState, ShopCard
from pylatro_agent.action import ActionType, decode_action
from pylatro_agent.constants import UPCOMING_SCALAR_START, ActionRange, SubPhase
from pylatro_agent.env import BalatroEnv
from pylatro_agent.heuristic import HeuristicAgent
from pylatro_agent.joker_layout import _score_order, order_candidates
from pylatro_agent.masks import compute_action_mask
from pylatro_agent.subset_actions import consumable_subset_indices
from pylatro_agent.tokenizer import Tokenizer
from pylatro_agent.vocab import build_vocab


@pytest.fixture(scope="module")
def data():
    return load_game_data()


@pytest.fixture(scope="module")
def tokenizer(data):
    return Tokenizer(vocab=build_vocab(data))


def _same(a, b) -> bool:
    return all(
        np.array_equal(getattr(a, key), getattr(b, key))
        for key in ("tokens", "token_types", "scalars", "attention_mask", "action_mask")
    )


@pytest.mark.parametrize("seed,stake", [(1, 1), (2, 1), (3, 3)])
def test_upcoming_target_matches_the_blind_that_is_played_next(data, seed, stake) -> None:
    env = BalatroEnv(seed=seed, data=data, enable_teacher=False, stake=stake, deck_key="b_red")
    agent = HeuristicAgent()
    obs, _ = env.reset(seed=seed)
    announced, checked = None, 0
    for _ in range(400):
        phase, target = env._sub_phase, math.expm1(10 * float(obs["scalars"][UPCOMING_SCALAR_START]))
        if phase == SubPhase.CHOOSE_ACTION:
            real = env._controller.blind_target()
            assert target == pytest.approx(real, rel=1e-4)
            if announced is not None:
                assert announced == pytest.approx(real, rel=1e-4)
                checked, announced = checked + 1, None
        elif phase in (SubPhase.SHOP, SubPhase.BLIND_SELECT):
            announced = target
        action = agent.select_action(env.state, phase, env.action_masks(), round_score=env._controller.round_score)
        if action in (ActionRange.BLIND_SKIP, ActionRange.BLIND_REROLL):
            announced = None
        obs, _, terminated, truncated, _ = env.step(int(action))
        if terminated or truncated:
            break
    assert checked >= 2


def _hand_state(data):
    state = create_run_state("hidden_info", data=data)
    start_blind(state, "Small")
    return state


def test_hidden_cards_and_draw_order_do_not_change_the_observation(data, tokenizer) -> None:
    state = _hand_state(data)
    assert len(state.hand_cards) == 8
    for index in (1, 4):
        state.hand_cards[index].face_down = True

    def observe():
        mask = compute_action_mask(state, SubPhase.CHOOSE_ACTION)
        return tokenizer.tokenize(state, SubPhase.CHOOSE_ACTION, action_mask=mask)

    before = observe()
    Random(0).shuffle(state.draw_pile)
    assert _same(before, observe())
    hidden = state.hand_cards[1]
    hidden.center_key, hidden.edition_key, hidden.seal, hidden.perma_bonus = "m_glass", "polychrome", "Red", 50
    hidden.rank, hidden.suit = ("A", "Hearts") if (hidden.rank, hidden.suit) != ("A", "Hearts") else ("K", "Clubs")
    after = observe()
    assert np.array_equal(before.tokens, after.tokens)
    state.hand_cards[1].face_down = False
    assert not np.array_equal(before.tokens, observe().tokens)


def _pack(state, *keys, front=None):
    state.pack = PackState(
        booster_key="p_arcana_normal_1", state_name="TAROT_PACK", choices_remaining=1,
        cards=[ShopCard(center_key=k, card_type="Tarot", cost=0, base_cost=0, front_key=front) for k in keys],
    )


def test_offered_enhancement_is_visible(data, tokenizer) -> None:
    state = _hand_state(data)
    seen = set()
    for center in ("c_base", "m_glass", "m_steel"):
        _pack(state, center, front="H_K")
        seen.add(tokenizer.tokenize(state, SubPhase.BOOSTER_PACK).tokens.tobytes())
    assert len(seen) == 3


def _pack_env(data, key):
    env = BalatroEnv(seed=5, data=data, enable_teacher=False, deck_key="b_red")
    env.reset(seed=5)
    env.step(int(ActionRange.BLIND_PLAY))
    _pack(env.state, key)
    env._sub_phase = SubPhase.BOOSTER_PACK
    return env


def test_policy_picks_the_cards_of_a_claimed_tarot(data) -> None:
    env = _pack_env(data, "c_justice")  # Glass, one card
    held = len(env.state.consumables)
    obs, _, terminated, truncated, info = env.step(int(ActionRange.PACK_CLAIM_START))
    assert "error" not in info and not terminated and not truncated
    legal = [decode_action(int(a)) for a in np.flatnonzero(obs["action_mask"])]
    assert len(legal) == len(env.state.hand_cards)
    assert {(a.action_type, a.index) for a in legal} == {(ActionType.USE_CONSUMABLE_HAND_SUBSET, held)}

    wanted = next(a for a in np.flatnonzero(obs["action_mask"]) if
                  consumable_subset_indices(decode_action(int(a)).detail) == (6,))
    card = env.state.hand_cards[6]
    _, _, _, _, info = env.step(int(wanted))
    assert "error" not in info
    assert card.center_key == "m_glass"
    assert env.state.pack is None and env._sub_phase == SubPhase.SHOP
    assert len(env.state.consumables) == held


def test_teacher_answers_the_target_step(data) -> None:
    env = _pack_env(data, "c_justice")
    obs, *_ = env.step(int(ActionRange.PACK_CLAIM_START))
    action = HeuristicAgent().select_action(env.state, SubPhase.BOOSTER_PACK, obs["action_mask"], round_score=0)
    assert obs["action_mask"][action]


def test_untargeted_pack_cards_are_still_one_step(data) -> None:
    env = _pack_env(data, "c_hermit")
    env.step(int(ActionRange.PACK_CLAIM_START))
    assert env.state.pack is None


def test_baseball_card_order_is_the_best_order(data) -> None:
    # j_steel_joker/j_banner etc. mix rarities; Uncommon Jokers must follow the additive Common ones.
    for keys in (("j_mime", "j_baseball", "j_joker", "j_jolly"), ("j_fibonacci", "j_joker", "j_baseball", "j_scholar")):
        state = _hand_state(data)
        for key in keys:
            add_joker(state, key)
        count, play = len(keys), (0, 1, 2, 3, 4)
        best = max(_score_order(state, play, order)[0] for order in permutations(range(count)))
        assert max(_score_order(state, play, order)[0] for order in order_candidates(state, count)) == best
