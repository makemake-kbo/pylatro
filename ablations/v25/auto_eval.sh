#!/bin/bash
# Dev-panel greedy eval of v25 checkpoints, paired against u550 (886/1200). Pauses training while it runs.
cd "$(dirname "$0")/../.."
V=ablations/v25; RUN=${RUN:-run_a}
for u in ${UPDATES:-50 100 150 200}; do
  until [ -f $V/$RUN/checkpoints/ppo_update$u.pt ] || ! pgrep -f "v25/ppo_run.py" >/dev/null; do sleep 60; done
  [ -f $V/$RUN/checkpoints/ppo_update$u.pt ] || { echo "run ended before u$u"; break; }
  sleep 20
  REF=ablations/v22/eval/g_u550 ablations/v22/eval_ckpt.sh $V/$RUN/checkpoints/ppo_update$u.pt v25_${RUN}_u$u > $V/eval_${RUN}_u$u.log 2>&1
  echo "u$u: $(grep -E '^total' $V/eval_${RUN}_u$u.log | tr '\n' ';')"
done
