#!/usr/bin/env bash
# Train the grid's networks: both backbones and both activity heads, on every task and seed.
# Extra arguments are passed on to Hydra, such as `device=cuda:1`.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/train.py -m \
  task=sepsis,bpic12,bpic17,bpic19 \
  model/backbone=lstm,transformer \
  model/activity_head=softmax,heteroscedastic \
  seed=0,1,2 \
  "$@"
