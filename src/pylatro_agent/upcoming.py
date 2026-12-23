"""What the next blind and this Ante's Boss demand, against what the build has shown it can score.

Between blinds ``round_resets.blind`` still describes the blind just beaten, so the older target scalars
read a stale number in every shop, pack and blind selection. These features always look forward.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .constants import SubPhase

if TYPE_CHECKING:
    from pylatro.models import RunState

    from .history import PlayHistoryTracker

_HEADROOM_LIMIT = 8.0  # log2: 256 times too weak or too strong


def _target(state: RunState, blind: dict, disabled: bool) -> float:
    from pylatro import get_blind_amount, stake_scaling

    mult = float(blind.get("mult", 1))
    if disabled:  # as pylatro.blind.blind_multiplier
        mult /= {"The Wall": 2, "Violet Vessel": 3}.get(str(blind.get("name", "")), 1)
    return math.floor(get_blind_amount(state.round_resets.ante, stake_scaling(state.stake)) * mult)


def _headroom(best_hand: float, hands: int, target: float) -> float:
    """log2 of (best recent hand x hands) over the target, scaled to about [-2, 2]."""
    if best_hand <= 0 or hands <= 0:
        return -_HEADROOM_LIMIT / 4.0
    ratio = math.log2(best_hand * hands / max(target, 1.0))
    return min(max(ratio, -_HEADROOM_LIMIT), _HEADROOM_LIMIT) / 4.0


def upcoming_features(
    state: RunState, sub_phase: SubPhase, round_score: float, history: PlayHistoryTracker | None
) -> tuple[float, ...]:
    """(next target, Boss target, best recent hand, headroom for the next blind, for the Boss, blind disabled).

    Amounts are log1p / 10. During play the next blind is the current one and its remaining score and hands
    count. The best hand is the largest of the three retained blinds.
    """
    playing = sub_phase == SubPhase.CHOOSE_ACTION
    resets = state.round_resets
    choices = resets.blind_choices
    boss = state.data.blinds.get(choices.get("Boss", ""), {})
    chicot = any(joker.center_key == "j_chicot" and not joker.debuff for joker in state.jokers)
    on_boss = state.blind_on_deck == "Boss"
    if playing and resets.blind:
        blind = resets.blind
    else:
        blind = state.data.blinds.get(choices.get(state.blind_on_deck or "Small", ""), {})

    def round_hands(target_blind: dict) -> int:
        return 1 if target_blind.get("key") == "bl_needle" and not chicot else int(resets.hands)

    best = 0.0
    if history is not None:
        for played in history.rounds:
            best = max([best, float(played.omitted.max_score), *(float(event.score) for event in played.events)])
    disabled_now = bool(playing and state.blind_disabled)
    next_target = _target(state, blind, disabled_now or (on_boss and chicot))
    boss_target = next_target if playing and on_boss else _target(state, boss, chicot)
    if playing:
        next_room = _headroom(best, int(state.current_round.hands_left), max(next_target - max(round_score, 0.0), 1.0))
    else:
        next_room = _headroom(best, round_hands(blind), next_target)
    boss_room = next_room if playing and on_boss else _headroom(best, round_hands(boss), boss_target)
    return (
        math.log1p(next_target) / 10.0,
        math.log1p(boss_target) / 10.0,
        math.log1p(best) / 10.0,
        next_room,
        boss_room,
        1.0 if disabled_now else 0.0,
    )
