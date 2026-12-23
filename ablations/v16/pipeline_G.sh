#!/bin/bash
# v16_F recipe on twice the data: ablations/v16/games + games_b (4,800 teacher games, 15 decks).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=ablations/pilot_v68
V=ablations/v16
echo "[$(date +%H:%M)] training v16_G on $(ls $V/games_ab/*.parquet | wc -l) games"
.venv/bin/python $P/train_arm.py v16_G --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 --games-dir $V/games_ab > $V/train_G.log 2>&1
CK=$P/arms/v16_G/checkpoints/supervised_epoch5.pt
echo "[$(date +%H:%M)] evaluating"
mkdir -p $V/eval_G
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  out=$V/eval_G/${deck}_greedy
  [ -f $out/summary.json ] || .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $CK --output-dir $out \
    --eval-workers 8 --panel development --mode greedy --deck $deck --training-manifest $V/games_ab/train_seeds.json > $out.log 2>&1
  .venv/bin/python -c "import json;s=json.load(open('$out/summary.json'));print('$deck greedy', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2))"
done
.venv/bin/python $P/offline_diag.py $CK $V/diag_G --games-dir $V/games_ab --heldout-dir $V/heldout 2>&1 | grep -v "Offline predictions"
echo "[$(date +%H:%M)] done"
