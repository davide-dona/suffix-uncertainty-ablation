#!/usr/bin/env bash
# Generate the test suffixes of every trained network: each grid network under both settings of
# the epistemic switch, which gives its two cells, and the original U-ED-LSTM with MC dropout
# only. A kind of network with no training directory yet is skipped. Extra arguments are passed
# on to Hydra.
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob
improved=(outputs/train/*/*-improved/seed_*)
original=(outputs/train/*/*-original/seed_*)
if (( ${#improved[@]} )); then
  uv run python scripts/generate.py -m "train_dir=$(IFS=,; echo "${improved[*]}")" \
    sampling=mc_dropout,deterministic "$@"
fi
if (( ${#original[@]} )); then
  uv run python scripts/generate.py -m "train_dir=$(IFS=,; echo "${original[*]}")" \
    sampling=mc_dropout "$@"
fi
