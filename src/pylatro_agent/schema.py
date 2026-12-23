"""Dependency-free observation/checkpoint schema metadata.

The standalone deployment validator reads this file without importing the
agent or engine. Keep it free of imports and runtime initialization.
"""

# Bump when observation/action layout or interpretation becomes incompatible.
# v13 fixes phase-aware risk/progress and exposes economy/card-state inputs.
# Cached v12 teacher data and strict-resume checkpoints must not be reused.
# v14 appends deck id and stake scalars so one policy can condition on the run setup.
# v15 puts engine-exact guaranteed chips and remaining-blind coverage on play candidates.
# v16 lists play candidates best-score first and adds padded variants of the best cores.
# v17 adds discard candidates that keep a draw plan, with the redraw's completion odds.
# v18 replaces them with discard intents: the policy picks a plan and a count, code the cards.
# v20 adds per-card Joker round targets (Mail-In rank, Idol card, Ancient/Castle suit) as a bitmask.
# v21 adds the upcoming/Boss target and headroom scalars and the enhancement of offered playing cards, hides
# face-down cards and the draw order, and lets the policy pick the hand cards of a claimed pack consumable.
TOKENIZER_VERSION = 21
TOKENIZER_SEMANTICS = "v21_upcoming_and_hidden"

# Historical semantics retained only for the explicit actor-transfer path.
ACTOR_TRANSFER_SCHEMAS = {
    11: "v8_conditional_survival_critic",
    12: "v12_joker_state_archive",
    13: "v13_phase_risk_economy_card_state",
    14: "v14_deck_stake_context",
    15: "v15_exact_play_scores",
    16: "v16_padded_play_candidates",
    17: "v17_plan_discards",
    20: "v20_round_targets",
    TOKENIZER_VERSION: TOKENIZER_SEMANTICS,
}
