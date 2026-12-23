#!/bin/bash
# 1) confirmation panel for ppo_f u500 vs v20_L; 2) train ppo_g u500->600 with entropy 0;
# 3) dev panel at 550/600 vs v20_L and paired vs f_u500.
cd "$(dirname "$0")/../.."
V=ablations/v22
PANEL=confirmation REF=$V/eval/v20_L_conf $V/eval_ckpt.sh $V/ppo_f/checkpoints/ppo_update500.pt f_u500_conf > $V/eval_f_u500_conf.log 2>&1
echo "confirmation u500:"; grep -E "^b_|^total" $V/eval_f_u500_conf.log
.venv/bin/python $V/ppo_run.py $V/ppo_g --updates 600 --envs 30 --ref-kl 0.01 --temp 1.5 --danger-temp 1.0 \
  --lr 3e-6 --entropy 0.0 --resume $V/ppo_f/checkpoints/ppo_update500.pt > $V/ppo_g.log 2>&1 &
sleep 120
for u in 550 600; do
  until [ -f $V/ppo_g/checkpoints/ppo_update$u.pt ] || ! pgrep -f "ppo_run.py $V/ppo_g" >/dev/null; do sleep 60; done
  [ -f $V/ppo_g/checkpoints/ppo_update$u.pt ] || { echo "ppo_g ended before u$u"; break; }
  sleep 30
  $V/eval_ckpt.sh $V/ppo_g/checkpoints/ppo_update$u.pt g_u$u > $V/eval_g_u$u.log 2>&1
  REF=$V/eval/f_u500 $V/eval_ckpt.sh $V/ppo_g/checkpoints/ppo_update$u.pt g_u$u | grep ^total | sed 's/v20_L/u500 /' >> $V/eval_g_u$u.log
  echo "u$u: $(grep ^total $V/eval_g_u$u.log | tr '\n' ';')"
done
wait
