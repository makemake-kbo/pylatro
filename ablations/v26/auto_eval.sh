#!/bin/bash
# Baseline: v25 u200 at Green. Then each v26 checkpoint at White (paired vs v25 u200) and Green (paired vs v25 u200 at Green).
cd "$(dirname "$0")/../.."
V=ablations/v26; RUN=${RUN:-run_a}; TRAIN_PID=$(cat $V/$RUN/pid)
U200=ablations/v25/run_a/checkpoints/ppo_update200.pt
REF=ablations/v26/eval/v25_u200_stake3 $V/eval_stake.sh $U200 v25_u200 > $V/eval_v25_u200_stake3.log 2>&1 || true
for u in ${UPDATES:-50 100 150 200}; do
  until [ -f $V/$RUN/checkpoints/ppo_update$u.pt ] || ! kill -0 $TRAIN_PID 2>/dev/null; do sleep 60; done
  [ -f $V/$RUN/checkpoints/ppo_update$u.pt ] || break
  REF=ablations/v22/eval/v25_run_a_u200 ablations/v22/eval_ckpt.sh $V/$RUN/checkpoints/ppo_update$u.pt v26_${RUN}_u$u > $V/eval_${RUN}_u${u}_white.log 2>&1
  $V/eval_stake.sh $V/$RUN/checkpoints/ppo_update$u.pt v26_${RUN}_u$u > $V/eval_${RUN}_u${u}_green.log 2>&1
done
