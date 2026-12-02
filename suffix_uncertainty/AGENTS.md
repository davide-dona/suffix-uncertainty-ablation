# Library Guide

`suffix_uncertainty/` holds all reusable code. Scripts choose what to build from configuration; the
library computes. Library functions take the configuration groups they need, never a whole stage
configuration.

## Areas

| Area | Responsibility |
| --- | --- |
| `datasets/` | Event log loading, splits, encoding, and tensor batches. |
| `models/` | The shared model interface, architectures, and checkpoint persistence. |
| `training/` | The training loop, optimization, validation, and early stopping. |
| `evaluation/` | Suffix sampling for scoring, metrics, and uncertainty measures. |

Read [`models/AGENTS.md`](models/AGENTS.md) before working on models.

## Shared Contracts

- Each module owns one family of objects behind a shared interface; configuration chooses its
  members through `hydra.utils.instantiate`.
- Every value that changes results comes from configuration, never from a constant in code.
- Tensor and array shapes are annotated with jaxtyping.
- Import modules, not names, except from `typing`, `collections.abc`, and `jaxtyping`.
- Library code never imports from `scripts/`.
