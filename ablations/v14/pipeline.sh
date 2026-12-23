#!/bin/bash
# v14 deck-context scale-up: multi-deck V68 data -> supervised (entity_sale_subset) -> eval.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=ablations/pilot_v68
V=ablations/v14
DECKS=b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic
echo "[$(date +%H:%M)] generating train games"
uv run --no-sync python $P/gen.py $V/games 2400 --seed-start 4000000 --decks $DECKS > $V/gen.log 2>&1
echo "[$(date +%H:%M)] generating heldout games"
uv run --no-sync python $P/gen.py $V/heldout 150 --seed-start 4500000 --decks $DECKS > $V/gen_heldout.log 2>&1
echo "[$(date +%H:%M)] training"
uv run --no-sync python $P/train_arm.py v14_C --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 --games-dir $V/games > $V/train.log 2>&1
CK=$P/arms/v14_C/checkpoints/supervised_epoch5.pt
echo "[$(date +%H:%M)] evaluating"
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  for mode in greedy sampled; do
    out=$V/eval/${deck}_${mode}
    [ -f $out/summary.json ] || uv run --no-sync python tools/evaluate_checkpoint.py --checkpoint $CK --output-dir $out \
      --eval-workers 8 --panel development --mode $mode --deck $deck --training-manifest $V/games/train_seeds.json > $out.log 2>&1
    python3 -c "import json;s=json.load(open('$out/summary.json'));print('$deck $mode', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2))"
  done
done
uv run --no-sync python $P/offline_diag.py $CK $V/diag --games-dir $V/games --heldout-dir $V/heldout 2>&1 | grep -v "Offline predictions"
echo "[$(date +%H:%M)] done"
