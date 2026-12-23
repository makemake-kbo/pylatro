#!/bin/bash
# After v16_G (pid 77851) and the v17 data (pid 79808): train v17_H on the same 4,800 games,
# evaluate it like F and G, then run 15-deck DAgger from the arm with the most panel wins.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=ablations/pilot_v68
V=ablations/v17
V16=/private/tmp/claude-501/-Users-makemake-Documents-code-python-pylatro/49370977-18b1-4c61-9c1f-8547d051b411/scratchpad/frozen_v16/src
V17=/private/tmp/claude-501/-Users-makemake-Documents-code-python-pylatro/49370977-18b1-4c61-9c1f-8547d051b411/scratchpad/v17tree/src
while kill -0 77851 2>/dev/null || kill -0 79808 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M)] training v17_H on $(ls $V/games_ab/*.parquet | wc -l) games"
PYTHONPATH=$V17 .venv/bin/python $P/train_arm.py v17_H --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 --games-dir $V/games_ab > $V/train_H.log 2>&1
CK=$P/arms/v17_H/checkpoints/supervised_epoch5.pt
echo "[$(date +%H:%M)] evaluating"
mkdir -p $V/eval_H
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  out=$V/eval_H/${deck}_greedy
  [ -f $out/summary.json ] || PYTHONPATH=$V17 .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $CK --output-dir $out \
    --eval-workers 8 --panel development --mode greedy --deck $deck --training-manifest $V/games_ab/train_seeds.json > $out.log 2>&1
  .venv/bin/python -c "import json;s=json.load(open('$out/summary.json'));print('$deck greedy', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2))"
done
PYTHONPATH=$V17 .venv/bin/python $P/offline_diag.py $CK $V/diag_H --games-dir $V/games_ab --heldout-dir $V/heldout 2>&1 | grep -v "Offline predictions"
wins() { .venv/bin/python -c "import json,sys;print(sum(json.load(open(f'{sys.argv[1]}/{d}_greedy/summary.json'))['wins'] for d in 'b_blue b_red b_black b_green b_painted b_checkered'.split()))" "$1" 2>/dev/null || echo 0; }
F=$(wins ablations/v16/eval_F); G=$(wins ablations/v16/eval_G); H=$(wins $V/eval_H)
ARM=v16_F; TREE=$V16; BEST=$F
if [ "$G" -gt "$BEST" ]; then ARM=v16_G; BEST=$G; fi
if [ "$H" -gt "$BEST" ]; then ARM=v17_H; TREE=$V17; BEST=$H; fi
echo "[$(date +%H:%M)] F=$F G=$G H=$H -> DAgger from $ARM"
PYTHONPATH=$TREE .venv/bin/python tools/dagger.py run --checkpoint $P/arms/$ARM/checkpoints/supervised_epoch5.pt \
  --out runs/dagger_${ARM}_15deck --device mps --workers 8 \
  --deck-key b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic \
  --exclude-seeds $V/games_ab/train_seeds.json $V/heldout/train_seeds.json > $V/dagger.log 2>&1
echo "[$(date +%H:%M)] DAgger exited $?"
