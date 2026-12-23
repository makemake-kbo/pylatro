#!/bin/bash
# Evaluate ppo_e at updates 450 and 500 on the dev panel: vs v20_L, and paired vs u400.
cd "$(dirname "$0")/../.."
V=ablations/v22
for u in 450 500; do
  until [ -f $V/ppo_e/checkpoints/ppo_update$u.pt ] || ! pgrep -f "ppo_run.py $V/ppo_e" >/dev/null; do sleep 60; done
  [ -f $V/ppo_e/checkpoints/ppo_update$u.pt ] || break
  sleep 30
  $V/eval_ckpt.sh $V/ppo_e/checkpoints/ppo_update$u.pt u$u > $V/eval_u$u.log 2>&1
  REF=$V/eval/u400 $V/eval_ckpt.sh $V/ppo_e/checkpoints/ppo_update$u.pt u$u | grep ^total | sed 's/v20_L/u400 /' >> $V/eval_u$u.log
  echo "u$u: $(grep ^total $V/eval_u$u.log | tr '\n' ';')"
done
