#!/bin/bash
# v14_C recipe and data, retrained after the Parquet shuffle fix (batches mixed across games).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=ablations/pilot_v68
V=ablations/v14
echo "[$(date +%H:%M)] training v14_D"
.venv/bin/python $P/train_arm.py v14_D --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 --games-dir $V/games > $V/train_D.log 2>&1
CK=$P/arms/v14_D/checkpoints/supervised_epoch5.pt
echo "[$(date +%H:%M)] evaluating"
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  out=$V/eval_D/${deck}_greedy
  mkdir -p $V/eval_D
  [ -f $out/summary.json ] || .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $CK --output-dir $out \
    --eval-workers 8 --panel development --mode greedy --deck $deck --training-manifest $V/games/train_seeds.json > $out.log 2>&1
  .venv/bin/python -c "import json;s=json.load(open('$out/summary.json'));print('$deck greedy', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2))"
done
.venv/bin/python $P/offline_diag.py $CK $V/diag_D --games-dir $V/games --heldout-dir $V/heldout 2>&1 | grep -v "Offline predictions"
echo "[$(date +%H:%M)] done"
