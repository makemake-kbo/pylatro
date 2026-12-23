#!/bin/bash
# Online evaluation matrix for one arm checkpoint.
# usage: eval_matrix.sh ARM CHECKPOINT [extra eps values...]
set -euo pipefail
cd "$(dirname "$0")"
ARM=$1; CKPT=$2; shift 2
ROOT=../..
MANIFEST=games/train_seeds.json
OUT=eval/$ARM
mkdir -p "$OUT"
ev() {  # name, args...
  local name=$1; shift
  [ -f "$OUT/$name/summary.json" ] && return
  rm -rf "$OUT/$name"
  (cd $ROOT && uv run --no-sync python tools/evaluate_checkpoint.py --checkpoint "ablations/pilot_v68/$CKPT" \
    --output-dir "ablations/pilot_v68/$OUT/$name" --eval-workers 8 "$@") > "$OUT/$name.log" 2>&1
  python3 -c "import json;s=json.load(open('$OUT/$name/summary.json'));print('$ARM $name', s['wins'],'/',s['games'], 'win', round(s['win_rate'],3), 'ante', round(s['mean_final_ante'],2))"
}
TRAIN200=$(python3 -c "import json;print(' '.join(map(str,json.load(open('$MANIFEST'))['seeds'][:200])))")
ev dev_greedy   --panel development --mode greedy  --deck b_blue --training-manifest "ablations/pilot_v68/$MANIFEST"
ev dev_sampled  --panel development --mode sampled --deck b_blue --training-manifest "ablations/pilot_v68/$MANIFEST"
ev train_greedy --seeds $TRAIN200 --kind demonstration_seed --mode greedy --deck b_blue --training-manifest "ablations/pilot_v68/$MANIFEST"
ev red_greedy   --panel development --mode greedy  --deck b_red  --training-manifest "ablations/pilot_v68/$MANIFEST"
for EPS in "$@"; do
  ev dev_greedy_eps$EPS  --panel development --mode greedy  --deck b_blue --hand-ar-mixture-eps $EPS --training-manifest "ablations/pilot_v68/$MANIFEST"
  ev dev_sampled_eps$EPS --panel development --mode sampled --deck b_blue --hand-ar-mixture-eps $EPS --training-manifest "ablations/pilot_v68/$MANIFEST"
done
