#!/bin/bash
# v15_E recipe on the same 2,400 games with the v16 tokenizer (padded exact-score play candidates).
# Waits for the v16 data and for the process WAIT_PID (the v15 pipeline) to release the GPU: one MPS job at a time.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=/private/tmp/claude-501/-Users-makemake-Documents-code-python-pylatro/49370977-18b1-4c61-9c1f-8547d051b411/scratchpad/v16tree/src
P=ablations/pilot_v68
V=ablations/v16
until [ "$(ls $V/heldout/*.parquet 2>/dev/null | wc -l)" -ge 150 ] && ! pgrep -f "pilot_v68/gen.py" > /dev/null \
  && ! { [ -n "${WAIT_PID:-}" ] && kill -0 "$WAIT_PID" 2>/dev/null; }; do sleep 60; done
echo "[$(date +%H:%M)] data ready: $(ls $V/games/*.parquet | wc -l) train games"
echo "[$(date +%H:%M)] training v16_F"
.venv/bin/python $P/train_arm.py v16_F --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 --games-dir $V/games > $V/train_F.log 2>&1
CK=$P/arms/v16_F/checkpoints/supervised_epoch5.pt
echo "[$(date +%H:%M)] evaluating"
mkdir -p $V/eval_F
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  out=$V/eval_F/${deck}_greedy
  [ -f $out/summary.json ] || .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $CK --output-dir $out \
    --eval-workers 8 --panel development --mode greedy --deck $deck --training-manifest $V/games/train_seeds.json > $out.log 2>&1
  .venv/bin/python -c "import json;s=json.load(open('$out/summary.json'));print('$deck greedy', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2))"
done
.venv/bin/python $P/offline_diag.py $CK $V/diag_F --games-dir $V/games --heldout-dir $V/heldout 2>&1 | grep -v "Offline predictions"
echo "[$(date +%H:%M)] done"
