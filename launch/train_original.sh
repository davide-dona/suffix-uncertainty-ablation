#!/usr/bin/env bash
# Train the original U-ED-LSTM on every task and seed. Extra arguments are passed on to Hydra.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/train.py -m \
  task=sepsis,bpic12,bpic17,bpic19 \
  model/backbone=lstm \
  model/activity_head=heteroscedastic \
  model.mask_schedule=per_step \
  setup=original \
  seed=0,1,2 \
  "$@"
