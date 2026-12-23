#!/bin/bash
# v18 tokenizer (discard intents: plan + count) data on the exact v16 seeds: same teacher games, new discard tokens.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=/private/tmp/claude-501/-Users-makemake-Documents-code-python-pylatro/49370977-18b1-4c61-9c1f-8547d051b411/scratchpad/v18tree/src
DECKS=b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic
V=ablations/v18
G="nice -n 8 .venv/bin/python ablations/pilot_v68/gen.py"
$G $V/heldout 150 --seed-start 4500000 --decks $DECKS --workers 8
$G $V/games 2400 --seed-start 4000000 --decks $DECKS --workers 8
$G $V/games_b 2400 --seed-start 4100000 --decks $DECKS --workers 8
mkdir -p $V/games_ab
for d in games games_b; do for f in $V/$d/game_*.parquet; do ln -sf "../$d/$(basename $f)" $V/games_ab/; done; done
.venv/bin/python -c "
import json
s=[x for d in ('games','games_b') for x in json.load(open('$V/'+d+'/train_seeds.json'))['seeds']]
assert len(s)==len(set(s))==4800
json.dump({'seeds':s},open('$V/games_ab/train_seeds.json','w'))"
echo "[$(date +%H:%M)] v18 data done: $(ls $V/games_ab/*.parquet | wc -l) train games"
