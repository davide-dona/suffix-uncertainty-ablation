# Configuration Guide

`config/<stage>.yaml` is the top-level configuration of `scripts/<stage>.py`. Its first default is
the stage schema registered by the script, so a misspelled key or a wrong type fails before the run
starts.

## Training groups

A training run composes one file from each group:

| Group | Holds |
| --- | --- |
| `task/` | The task name and the attributes the `Codec` reads, categorical, numeric, and log-scaled. |
| `model/_defaults.yaml` | The `SuffixNetwork`: embeddings, time head, shared width and dropout, `mask_schedule`. |
| `model/backbone/` | `lstm` or `transformer`, with their depth and sizes. |
| `model/activity_head/` | `softmax` or `heteroscedastic`: the aleatoric switch. |
| `setup/` | `improved` or `original`: optimizer, schedules, budget, and selection settings. |
| `setup/task/` | The per-task values of a setup, `<setup>_<task>.yaml`. Every pair needs one, since `validation_prefixes` has no default. |
| `wandb/` | The W&B project and mode; `disabled` for smoke runs. |

The improved setup's values come from pseval's deleted neural baselines, with their step budgets
converted to epochs per task. The original setup's values come from the U-ED-LSTM paper and its
public code, through `improper-suffix-metrics`. Each file cites its source. The original
U-ED-LSTM runs as `model/backbone=lstm model/activity_head=heteroscedastic setup=original
model.mask_schedule=per_step`.

## Contracts

- A schema used by one script lives in that script. A group several scripts share lives in one
  schema module of `suffix_uncertainty/`, which only scripts import.
- A value with no safe default is `MISSING` in the schema and is set on the command line.
- Each setting is defined once. Shared settings live in a `_defaults.yaml` that the group's files
  compose. A field no code reads is deleted.
- Nest groups in folders by the concern they configure, such as `model/` or `task/`, and build the
  objects they choose with `_target_`.
- Never add a node of `${...}` interpolations that copies fields of other groups.
- Stage outputs go to the Hydra run directory under `outputs/`.
