#!/bin/bash
# Train v20_L (tokenizer v20 + rebate/castle teacher) on v17_K's 9,600 seeds; evaluate on v17_K's six-deck Mac panel.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH PYLATRO_TEACHER_FIXES
P=ablations/pilot_v68
V=ablations/v20
echo "[$(date +%H:%M)] training v20_L on $(ls $V/games_abcd/*.parquet | wc -l) games"
.venv/bin/python $P/train_arm.py v20_L --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 --games-dir $V/games_abcd > $V/train_L.log 2>&1
CK=$P/arms/v20_L/checkpoints/supervised_epoch5.pt
echo "[$(date +%H:%M)] evaluating"
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  out=$P/arms/v20_L/eval_mac/${deck}_greedy
  mkdir -p $(dirname $out)
  [ -f $out/summary.json ] || .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $CK --device mps --output-dir $out \
    --eval-workers 14 --panel development --mode greedy --deck $deck --training-manifest $V/games_abcd/train_seeds.json > $out.log 2>&1
  .venv/bin/python -c "import json;s=json.load(open('$out/summary.json'));print('$deck', s['wins'],'/',s['games'])"
done
echo "[$(date +%H:%M)] done"
