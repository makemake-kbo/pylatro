#!/bin/bash
# Evaluate a PPO checkpoint on v20_L's six-deck development panel (greedy), paired against v20_L.
# usage: eval_ckpt.sh CHECKPOINT NAME     (pauses the PPO run while it uses the GPU)
set -uo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH PYLATRO_TEACHER_FIXES
CK=$1; NAME=$2; OUT=ablations/v22/eval/$NAME
PANEL=${PANEL:-development}; REF=${REF:-ablations/pilot_v68/arms/v20_L/eval_mac}
PIDS=$(pgrep -f ppo_run.py; for p in $(pgrep -f ppo_run.py); do pgrep -P $p; done)
[ -n "$PIDS" ] && kill -STOP $PIDS
trap '[ -n "$PIDS" ] && kill -CONT $PIDS' EXIT
for deck in b_blue b_red b_black b_green b_painted b_checkered; do
  out=$OUT/${deck}_greedy; mkdir -p $OUT
  [ -f $out/summary.json ] || .venv/bin/python tools/evaluate_checkpoint.py --checkpoint $CK --device mps --output-dir $out \
    --eval-workers 14 --panel $PANEL --mode greedy --deck $deck \
    --training-manifest ablations/v20/games_abcd/train_seeds.json > $out.log 2>&1
done
.venv/bin/python - "$OUT" "$REF" <<'PY'
import json, math, sys
from pathlib import Path
out = Path(sys.argv[1]); ref = Path(sys.argv[2])
load = lambda p: {r["seed"]: r["won"] for r in map(json.loads, p.open())}
ta = tb = a_only = b_only = 0
for d in ("b_blue", "b_red", "b_black", "b_green", "b_painted", "b_checkered"):
    a, b = load(out / f"{d}_greedy/outcomes.jsonl"), load(ref / f"{d}_greedy/outcomes.jsonl")
    s = sorted(set(a) & set(b)); wa, wb = sum(a[x] for x in s), sum(b[x] for x in s)
    ao, bo = sum(a[x] and not b[x] for x in s), sum(b[x] and not a[x] for x in s)
    ta += wa; tb += wb; a_only += ao; b_only += bo
    print(f"{d:12s} {wa:4d} vs v20_L {wb:4d}  ({len(s)} seeds; +{ao} / -{bo})")
z = (a_only - b_only) / math.sqrt(a_only + b_only) if a_only + b_only else 0.0
print(f"{'total':12s} {ta:4d} vs v20_L {tb:4d}  paired z {z:+.2f}")
PY
