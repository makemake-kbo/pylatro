#!/bin/bash
# v16 teacher data (padded exact-score play candidates), same seeds and decks as v14/v15.
# Runs from the scratch build of the v16 tokenizer so the main tree stays v15 while v15_E trains.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=/private/tmp/claude-501/-Users-makemake-Documents-code-python-pylatro/49370977-18b1-4c61-9c1f-8547d051b411/scratchpad/v16tree/src
nice -n 5 .venv/bin/python ablations/pilot_v68/gen.py ablations/v16/games 2400 --seed-start 4000000 --decks b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic --workers 10 > ablations/v16/gen.log 2>&1
nice -n 5 .venv/bin/python ablations/pilot_v68/gen.py ablations/v16/heldout 150 --seed-start 4500000 --decks b_red,b_blue,b_yellow,b_green,b_black,b_magic,b_nebula,b_ghost,b_abandoned,b_checkered,b_zodiac,b_painted,b_anaglyph,b_plasma,b_erratic --workers 10 > ablations/v16/gen_heldout.log 2>&1
