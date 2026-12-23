"""Blind targets and rewards by stake (1 White ... 8 Gold)."""

import pytest

from pylatro import create_run_state, get_blind_amount, load_game_data, stake_scaling
from pylatro.runtime import apply_end_of_round
from pylatro_agent.heuristic import HeuristicAgent


@pytest.fixture(scope="module")
def data():
    return load_game_data()


def test_stake_scaling_tiers() -> None:
    assert [stake_scaling(stake) for stake in range(1, 9)] == [1, 1, 2, 2, 2, 3, 3, 3]


@pytest.mark.parametrize("stake", range(1, 9))
def test_run_modifier_and_policy_target_use_the_same_tier(data, stake) -> None:
    state = create_run_state("stake_target", data=data, stake=stake)
    assert state.modifiers.get("scaling", 1) == stake_scaling(stake)
    state.round_resets.ante = 5
    state.blind_on_deck = "Big"
    assert HeuristicAgent()._get_blind_target(state) == int(get_blind_amount(5, stake_scaling(stake)) * 1.5)


def _round_payout(data, stake: int, blind_type: str) -> int:
    state = create_run_state("stake_reward", data=data, stake=stake)
    # Later blinds of an Ante are played with the earlier ones still marked Defeated.
    for earlier in ("Small", "Big", "Boss"):
        if earlier == blind_type:
            break
        state.round_resets.blind_states[earlier] = "Defeated"
    key = {"Small": "bl_small", "Big": "bl_big"}.get(blind_type) or state.round_resets.blind_choices["Boss"]
    state.round_resets.blind = data.blinds[key]
    state.round_resets.blind_states[blind_type] = "Defeated"
    state.dollars = 0
    state.current_round.hands_left = state.current_round.discards_left = 0
    return int(apply_end_of_round(state)["dollars"])


@pytest.mark.parametrize("blind_type,reward", [("Small", 3), ("Big", 4), ("Boss", 5)])
def test_red_stake_withholds_only_the_small_blind_reward(data, blind_type, reward) -> None:
    assert _round_payout(data, 1, blind_type) == reward
    assert _round_payout(data, 2, blind_type) == (0 if blind_type == "Small" else reward)
