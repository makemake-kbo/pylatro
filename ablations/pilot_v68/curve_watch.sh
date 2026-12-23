#!/bin/bash
# Greedy dev-panel eval for every epoch checkpoint of every arm, as they appear.
cd "$(dirname "$0")/../.."
while true; do
  for ck in ablations/pilot_v68/arms/*/checkpoints/supervised_epoch*.pt; do
    [ -f "$ck" ] || continue
    arm=$(echo "$ck" | cut -d/ -f4); ep=$(basename "$ck" .pt | sed 's/supervised_//')
    out=ablations/pilot_v68/eval/curve/${arm}_${ep}
    [ -f "$out/summary.json" ] && continue
    sleep 20; rm -rf "$out"
    uv run --no-sync python tools/evaluate_checkpoint.py --checkpoint "$ck" --output-dir "$out" --eval-workers 8 \
      --panel development --mode greedy --deck b_blue --training-manifest ablations/pilot_v68/games/train_seeds.json >/dev/null 2>&1
    python3 -c "import json;s=json.load(open('$out/summary.json'));print('$arm $ep greedy dev', s['wins'],'/',s['games'],'ante',round(s['mean_final_ante'],2), flush=True)" || echo "$arm $ep EVAL FAILED"
  done
  pgrep -f "train_arm.py|run_queue.sh" >/dev/null || break
  sleep 60
done
echo "curve watch done"
