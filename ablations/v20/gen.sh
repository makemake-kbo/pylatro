#!/bin/bash
# v20 data: teacher with rebate+castle round-target fixes, tokenizer v20 (round-target bits), v17_K's 9,600 train seeds.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH PYLATRO_TEACHER_FIXES   # main repo build; default fixes = rebate,castle
DECKS=b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic
V=ablations/v20
G="nice -n 8 .venv/bin/python ablations/pilot_v68/gen.py"
$G $V/heldout 150 --seed-start 4500000 --decks $DECKS --workers 14
for p in a:4000000 b:4100000 c:4200000 d:4300000; do
  $G $V/games_${p%%:*} 2400 --seed-start ${p##*:} --decks $DECKS --workers 14
done
mkdir -p $V/games_abcd
for d in a b c d; do for f in $V/games_$d/game_*.parquet; do ln -sf "../games_$d/$(basename $f)" $V/games_abcd/; done; done
.venv/bin/python -c "
import json
s=[x for d in 'abcd' for x in json.load(open('$V/games_'+d+'/train_seeds.json'))['seeds']]
assert len(s)==len(set(s))==9600
json.dump({'seeds':s},open('$V/games_abcd/train_seeds.json','w'))"
echo "[$(date +%H:%M)] v20 data done: $(ls $V/games_abcd/*.parquet | wc -l) train games"
