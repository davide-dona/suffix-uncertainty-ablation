# Scripts Guide

Each script is one pipeline stage and one Hydra entry point. It composes its configuration, builds
the library objects the configuration names, and calls the library. Logic lives in
`suffix_uncertainty/`, not here.

## Stages

| Stage | Reads | Writes |
| --- | --- | --- |
| `preprocess.py` | A raw event log | Preprocessed splits |
| `train.py` | Preprocessed splits | A checkpoint |
| `evaluate.py` | Preprocessed splits and a checkpoint | Scores |

Run a stage with `uv run python scripts/<stage>.py key=value ...`, and inspect its composed
configuration with `--cfg job`.

## Contracts

- Stages exchange files given as paths, and never import another script or redo its work, so any
  stage can be rerun alone.
- Save what a later stage reads; never save an intermediate nobody reads.
- Each script defines its configuration schema as a dataclass registered in Hydra's `ConfigStore`,
  named `<stage>_schema`.
