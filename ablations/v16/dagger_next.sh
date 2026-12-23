#!/bin/bash
# After pipeline_G (WAIT_PID) frees the GPU: 15-deck DAgger from whichever of v16_F / v16_G wins more on the six-deck panel.
set -euo pipefail
cd "$(dirname "$0")/../.."
V=ablations/v16
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
wins() { .venv/bin/python -c "import json,sys;print(sum(json.load(open(f'$V/eval_{sys.argv[1]}/{d}_greedy/summary.json'))['wins'] for d in 'b_blue b_red b_black b_green b_painted b_checkered'.split()))" "$1"; }
F=$(wins F); G=$(wins G || echo 0)
if [ "$G" -gt "$F" ]; then ARM=v16_G; else ARM=v16_F; fi
echo "[$(date +%H:%M)] F=$F G=$G -> DAgger from $ARM"
.venv/bin/python tools/dagger.py run --checkpoint ablations/pilot_v68/arms/$ARM/checkpoints/supervised_epoch5.pt \
  --out runs/dagger_v16_15deck --device mps --workers 8 \
  --deck-key b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic \
  --exclude-seeds $V/games_ab/train_seeds.json $V/heldout/train_seeds.json > $V/dagger.log 2>&1
echo "[$(date +%H:%M)] DAgger exited $?"
