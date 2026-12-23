#!/bin/bash
cd /Users/makemake/Documents/code/python/pylatro
PY=".venv/bin/python"; O=ablations/v20/teacher_ab
PYTHONPATH=src $PY ablations/v20/teacher_ab.py $O --arm none --games 2000
PYTHONPATH=src $PY ablations/v20/teacher_ab.py $O --arm rebate --only-held j_mail
PYTHONPATH=src $PY ablations/v20/teacher_ab.py $O --arm castle --only-held j_castle
PYTHONPATH=src $PY ablations/v20/teacher_ab.py $O --arm runner --only-held j_runner
PYTHONPATH=src $PY ablations/v20/teacher_ab.py $O --arm rebate,castle,runner --only-held j_mail,j_castle,j_runner
PYTHONPATH=src $PY ablations/v20/teacher_ab.py $O --report
echo "=== resuming joker credit ==="
PYTHONPATH=/private/tmp/claude-501/-Users-makemake-Documents-code-python-pylatro/49370977-18b1-4c61-9c1f-8547d051b411/scratchpad/v17export/src $PY ablations/v19/joker_credit.py ablations/v19/credit_mac --games 1000 --seed-start 4900000 --workers 15 >> ablations/v19/credit_mac.log 2>&1
