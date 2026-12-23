#!/bin/bash
# Start v28 once v27 training has exited, then evaluate u50/100/150/200 on the White panel vs v25 u200.
cd "$(dirname "$0")/../.."
V27=$(cat ablations/v27/run_a/pid)
while kill -0 $V27 2>/dev/null; do sleep 60; done
mkdir -p ablations/v28/run_a
.venv/bin/python ablations/v28/ppo_run.py ablations/v28/run_a --headroom-w 0 > ablations/v28/run_a/train.log 2>&1 &
P=$!; echo $P > ablations/v28/run_a/pid; caffeinate -i -s -w $P >/dev/null 2>&1 &
for u in 50 100 150 200; do
  until [ -f ablations/v28/run_a/checkpoints/ppo_update$u.pt ] || ! kill -0 $P 2>/dev/null; do sleep 60; done
  [ -f ablations/v28/run_a/checkpoints/ppo_update$u.pt ] || break
  REF=ablations/v22/eval/v25_run_a_u200 ablations/v22/eval_ckpt.sh ablations/v28/run_a/checkpoints/ppo_update$u.pt v28_run_a_u$u > ablations/v28/eval_run_a_u${u}.log 2>&1
done
