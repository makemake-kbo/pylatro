#!/bin/bash
# Replaces ablations/v17/chain2.sh so v18 trains before DAgger. Waits for the running v17_H training
# (pid 21467), evaluates it, then trains and evaluates v18_I once its data is ready (gen pid 31543), then v16_G,
# then runs 15-deck DAgger from the arm with the most development-panel wins among F, G, H and I.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=ablations/pilot_v68
S=/private/tmp/claude-501/-Users-makemake-Documents-code-python-pylatro/49370977-18b1-4c61-9c1f-8547d051b411/scratchpad
V16=$S/frozen_v16/src
V17=$S/v17tree/src
V18=$S/v18tree/src

train() {  # name tree games-dir log
  echo "[$(date +%H:%M)] training $1 on $(ls $3/*.parquet | wc -l) games"
  PYTHONPATH=$2 .venv/bin/python $P/train_arm.py $1 --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 \
    --games-dir $3 > $4 2>&1
}

evaluate() {  # name tree games-dir eval-dir diag-dir heldout-dir
  local name=$1 tree=$2 games=$3 evals=$4 diag=$5 heldout=$6
  local ck=$P/arms/$name/checkpoints/supervised_epoch5.pt
  echo "[$(date +%H:%M)] evaluating $name"
  mkdir -p $evals
  for deck in b_blue b_red b_black b_green b_painted b_checkered; do
    local out=$evals/${deck}_greedy
    [ -f $out/summary.json ] || PYTHONPATH=$tree .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $ck \
      --output-dir $out --eval-workers 8 --panel development --mode greedy --deck $deck \
      --training-manifest $games/train_seeds.json > $out.log 2>&1
    .venv/bin/python -c "import json;s=json.load(open('$out/summary.json'));print('$name $deck greedy', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2))"
  done
  PYTHONPATH=$tree .venv/bin/python $P/offline_diag.py $ck $diag --games-dir $games --heldout-dir $heldout 2>&1 \
    | grep -v "Offline predictions"
}

while kill -0 21467 2>/dev/null; do sleep 60; done
[ -f $P/arms/v17_H/checkpoints/supervised_epoch5.pt ] || { echo "v17_H did not finish"; exit 1; }
evaluate v17_H $V17 ablations/v17/games_ab ablations/v17/eval_H ablations/v17/diag_H ablations/v17/heldout

while kill -0 31543 2>/dev/null; do sleep 60; done
train v18_I $V18 ablations/v18/games_ab ablations/v18/train_I.log
evaluate v18_I $V18 ablations/v18/games_ab ablations/v18/eval_I ablations/v18/diag_I ablations/v18/heldout

train v16_G $V16 ablations/v16/games_ab ablations/v16/train_G.log
evaluate v16_G $V16 ablations/v16/games_ab ablations/v16/eval_G ablations/v16/diag_G ablations/v16/heldout

wins() { .venv/bin/python -c "import json,sys;print(sum(json.load(open(f'{sys.argv[1]}/{d}_greedy/summary.json'))['wins'] for d in 'b_blue b_red b_black b_green b_painted b_checkered'.split()))" "$1" 2>/dev/null || echo 0; }
F=$(wins ablations/v16/eval_F); G=$(wins ablations/v16/eval_G); H=$(wins ablations/v17/eval_H); I=$(wins ablations/v18/eval_I)
ARM=v16_F; TREE=$V16; BEST=$F
if [ "$G" -gt "$BEST" ]; then ARM=v16_G; BEST=$G; fi
if [ "$H" -gt "$BEST" ]; then ARM=v17_H; TREE=$V17; BEST=$H; fi
if [ "$I" -gt "$BEST" ]; then ARM=v18_I; TREE=$V18; BEST=$I; fi
echo "[$(date +%H:%M)] F=$F G=$G H=$H I=$I -> DAgger from $ARM"
PYTHONPATH=$TREE .venv/bin/python tools/dagger.py run --checkpoint $P/arms/$ARM/checkpoints/supervised_epoch5.pt \
  --out runs/dagger_${ARM}_15deck --device mps --workers 8 \
  --deck-key b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic \
  --exclude-seeds ablations/v17/games_ab/train_seeds.json ablations/v17/heldout/train_seeds.json > ablations/v18/dagger.log 2>&1
echo "[$(date +%H:%M)] DAgger exited $?"
