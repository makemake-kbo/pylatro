#!/bin/bash
# Development panel: look-ahead search with the refit u550 critic, paired against the existing greedy u550 panel.
cd "$(dirname "$0")/../.."
V=ablations/v23
.venv/bin/python $V/lookahead_eval.py $V/critic_u550/critic_ft.pt $V/search_refit_u550 --search --workers 12 > $V/search_refit_u550.log 2>&1
echo "refit-critic search vs greedy u550:"; .venv/bin/python $V/lookahead_eval.py --compare $V/search_refit_u550 $V/greedy_u550_ref
