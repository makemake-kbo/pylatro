#!/bin/bash
# v14_D recipe on the same 2,400 games, with engine-exact play-candidate scores (v15) and shop-gain targets.
# Waits for the data and for the GPU (one MPS job at a time).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=ablations/pilot_v68
V=ablations/v15
until [ "$(ls $V/heldout/*.parquet 2>/dev/null | wc -l)" -ge 150 ] && ! pgrep -f "pilot_v68/gen.py" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M)] data ready: $(ls $V/games/*.parquet | wc -l) train games"
# PPO hand-off tests borrow the GPU while data generates; training takes it back.
pkill -f "train.py ppo" || true
sleep 20
echo "[$(date +%H:%M)] training v15_E"
.venv/bin/python $P/train_arm.py v15_E --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 --games-dir $V/games > $V/train_E.log 2>&1
CK=$P/arms/v15_E/checkpoints/supervised_epoch5.pt
echo "[$(date +%H:%M)] evaluating"
mkdir -p $V/eval_E
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  out=$V/eval_E/${deck}_greedy
  [ -f $out/summary.json ] || .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $CK --output-dir $out \
    --eval-workers 8 --panel development --mode greedy --deck $deck --training-manifest $V/games/train_seeds.json > $out.log 2>&1
  .venv/bin/python -c "import json;s=json.load(open('$out/summary.json'));print('$deck greedy', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2))"
done
.venv/bin/python $P/offline_diag.py $CK $V/diag_E --games-dir $V/games --heldout-dir $V/heldout 2>&1 | grep -v "Offline predictions"
echo "[$(date +%H:%M)] done"
