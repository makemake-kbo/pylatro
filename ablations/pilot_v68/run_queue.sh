#!/bin/bash
# Run remaining arms sequentially after arm A finishes.
cd "$(dirname "$0")"
while pgrep -f "train_arm.py A_legacy" >/dev/null; do sleep 30; done
uv run --no-sync python train_arm.py B_subset --head subset_residual_v1 --eps 0.5 --epochs 5 > train_B.log 2>&1
uv run --no-sync python train_arm.py C_entity --head entity_sale_subset_residual_v1 --eps 0.5 --epochs 5 > train_C.log 2>&1
