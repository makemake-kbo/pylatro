#!/bin/bash
# After run_a's u150 panel: stop run_a, start run_b (Glass/Steel contribution reward x5), panels u50..200 vs v25 u200.
cd "$(dirname "$0")/../.."
until grep -q "^total" ablations/v28/eval_run_a_u150.log 2>/dev/null; do sleep 60; done
kill $(cat ablations/v28/queue.pid) 2>/dev/null
A=$(cat ablations/v28/run_a/pid); kill -CONT $A 2>/dev/null; kill $A
for i in $(seq 1 60); do kill -0 $A 2>/dev/null || break; sleep 2; done
kill -0 $A 2>/dev/null && kill -9 $A
mkdir -p ablations/v28/run_b
.venv/bin/python ablations/v28/ppo_run.py ablations/v28/run_b --headroom-w 0 --enh-w 0.05 --enh-create-w 0.15 --seed-start 80000000 > ablations/v28/run_b/train.log 2>&1 &
P=$!; echo $P > ablations/v28/run_b/pid; caffeinate -i -s -w $P >/dev/null 2>&1 &
for u in 50 100 150 200; do
  until [ -f ablations/v28/run_b/checkpoints/ppo_update$u.pt ] || ! kill -0 $P 2>/dev/null; do sleep 60; done
  [ -f ablations/v28/run_b/checkpoints/ppo_update$u.pt ] || break
  REF=ablations/v22/eval/v25_run_a_u200 ablations/v22/eval_ckpt.sh ablations/v28/run_b/checkpoints/ppo_update$u.pt v28_run_b_u$u > ablations/v28/eval_run_b_u${u}.log 2>&1
done
