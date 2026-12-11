#!/usr/bin/env bash
# Score every generated set of test suffixes. Extra arguments are passed on to Hydra.
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob
generations=(outputs/generate/*/*/seed_*/*)
uv run python scripts/score.py -m "generation_dir=$(IFS=,; echo "${generations[*]}")" "$@"
