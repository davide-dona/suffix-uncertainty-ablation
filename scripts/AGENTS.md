# Scripts Guide

Each script is one pipeline stage and one Hydra entry point. It composes its configuration, builds
the objects the configuration names, and calls `suffix_uncertainty`. Logic lives in
`suffix_uncertainty/`, not here.

## Stages

Each run of a stage handles one task and one network.

| Stage | Chooses | Reads | Writes |
| --- | --- | --- | --- |
| `train.py` | `task`, `model/backbone`, `model/activity_head`, `setup`, `seed` | A pseval task's train and validation splits | A checkpoint |
| `generate.py` | `train_dir`, `sampling`, `num_samples`, `seed` | A checkpoint | `generations.parquet`, through `pseval.generate` |
| `score.py` | `generation_dir` | `generations.parquet` | `scores.parquet`, through `pseval.score` |

Run a stage with `uv run python scripts/<stage>.py key=value ...`, and inspect its composed
configuration with `--cfg job`. Never run training, full generation, or scoring locally. A smoke
run on sepsis passes `wandb=disabled device=cpu setup.epochs=1`.

## Outputs

The network is named `<backbone>-<activity_head>-<setup>`. Every stage mirrors the run path of the
stage before, so `generate` and `score` read the task and the network from the directory they get:

| Stage | Directory | Holds |
| --- | --- | --- |
| `train` | `outputs/train/<task>/<network>/seed_<n>/` | the checkpoint |
| `generate` | `outputs/generate/<task>/<network>/seed_<n>/<sampling>/` | `generations.parquet` |
| `score` | `outputs/score/<task>/<network>/seed_<n>/<sampling>/` | `scores.parquet` |

## Logging

Every stage prints to the terminal through `suffix_uncertainty.console`: a banner of the settings
it runs under, each setup step with its duration, then its progress. `train.py` prints one line per
epoch, with the train and validation NLL of activity and time, and the headline pseval metrics of
both `Sampling` values on epochs that run them. `score.py` ends with the mean of every metric.

`train.py` logs to Weights & Biases, in a run named after its output directory:

- `train/{total,activity,time,penalty,learning_rate}` every step, and `train/teacher_forcing`;
- `validation/nll/{activity,time}`, the selection NLL, every epoch;
- `validation/<sampling>/<group>/<metric>`, pseval's validation metrics, every `metrics_interval`
  epochs.

## Launching

The scripts in `launch/` start every run of one stage with Hydra multirun (`-m`) and hold no logic
of their own. Extra arguments pass on to Hydra. A full run trains every configuration with the
seeds `0,1,2`.

- `train_grid.sh` sweeps `task`, `model/backbone`, `model/activity_head`, and `seed` under
  `setup=improved`.
- `train_original.sh` sweeps `task` and `seed` for the original U-ED-LSTM.
- `generate_grid.sh` generates every improved training directory under both `sampling` values, and
  every original one under `sampling=mc_dropout` only, since the original is the full cell alone.
- `score_grid.sh` scores every generation directory.

## Contracts

- Stages exchange files given as paths, and never import another script or redo its work, so any
  stage can be rerun alone.
- Save what a later stage reads; never save an intermediate nobody reads.
- Each script defines its configuration schema as a dataclass registered in Hydra's
  `ConfigStore`, named `<stage>_schema`.
