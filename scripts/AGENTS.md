# Scripts Guide

Each script is one pipeline stage and one Hydra entry point. It composes its configuration, builds
the library objects the configuration names, and calls the library. Logic lives in
`suffix_uncertainty/`, not here.

## Stages

| Stage | Reads | Writes |
| --- | --- | --- |
| `train.py` | A pseval task's train and validation splits | A checkpoint |
| `generate.py` | A checkpoint | `generations.parquet`, through `pseval.generate` |
| `score.py` | `generations.parquet` | `scores.parquet`, through `pseval.score` |

Generation and scoring are separate stages so a new pseval release can rescore old generations
without drawing them again.

Run a stage with `uv run python scripts/<stage>.py key=value ...`, and inspect its composed
configuration with `--cfg job`. Never run training, full generation, or scoring locally; pseval's
signature kernel runs on CUDA only.

## Contracts

- Stages exchange files given as paths, and never import another script or redo its work, so any
  stage can be rerun alone.
- Save what a later stage reads; never save an intermediate nobody reads.
- Each script defines its configuration schema as a dataclass registered in Hydra's `ConfigStore`,
  named `<stage>_schema`.
