#!/bin/bash
# After ppo_d reaches update 400: dev panel on u300..u400, pick the best (u275 included), then
# confirmation panel on that checkpoint and on v20_L, paired.
set -uo pipefail
cd "$(dirname "$0")/../.."
V=ablations/v22
until ! pgrep -f "ppo_run.py $V/ppo_d" >/dev/null; do sleep 60; done
[ -f $V/ppo_d/checkpoints/ppo_update400.pt ] || { echo "run ended without update 400; not evaluating"; exit 1; }
sleep 30
for u in 300 325 350 375 400; do
  $V/eval_ckpt.sh $V/ppo_d/checkpoints/ppo_update$u.pt u$u > $V/eval_u$u.log 2>&1
  echo "u$u: $(grep ^total $V/eval_u$u.log)"
done
best=$(for u in 275 300 325 350 375 400; do echo "$(grep ^total $V/eval_u$u.log | awk '{print $2}') $u"; done | sort -n | tail -1 | awk '{print $2}')
echo "best on development panel: u$best"
ck=$V/ppo_d/checkpoints/ppo_update$best.pt; [ -f $ck ] || ck=$V/ppo_c/checkpoints/ppo_update$best.pt
# v20_L on the confirmation panel first (reference for pairing; compared against itself, ignore its z)
PANEL=confirmation REF=$V/eval/v20_L_conf $V/eval_ckpt.sh ablations/pilot_v68/arms/v20_L/checkpoints/supervised_epoch5.pt v20_L_conf > $V/eval_v20_L_conf.log 2>&1
PANEL=confirmation REF=$V/eval/v20_L_conf $V/eval_ckpt.sh $ck u${best}_conf > $V/eval_u${best}_conf.log 2>&1
echo "confirmation panel, u$best vs v20_L:"; grep -A7 "^b_blue" $V/eval_u${best}_conf.log
