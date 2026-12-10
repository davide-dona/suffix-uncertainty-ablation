# Library Guide

`suffix_uncertainty/` holds all reusable code. Scripts choose what to build from configuration; the
library computes. Library functions take the configuration groups they need, never a whole stage
configuration.

## Areas

| Area | Responsibility |
| --- | --- |
| `datasets/` | Model-side encoding of a pseval task, fitted on `Task.train`, and tensor batches. |
| `models/` | The shared model interface, architectures, and checkpoint persistence. |
| `training/` | The training loop, optimization, and checkpoint selection with `pseval.validate`. |
| `analysis/` | Ablation-specific tables and figures, read from pseval scores files. |

Read [`models/AGENTS.md`](models/AGENTS.md) before working on models.

## The pseval Boundary

- pseval owns the tasks, their splits, test generation, and every metric. Splitting, filtering,
  and scoring are never reimplemented here.
- Use only pseval's public API, the names `pseval/__init__.py` exports. Never touch a private
  member such as `Task._test`: the test split is reached only through `pseval.generate` and
  `pseval.score`.
- Training and checkpoint selection read `Task.train` and `Task.validation` only.
- A metric that applies to any suffix model belongs in pseval, with a new release. `analysis/`
  only reads scores files.

## Shared Contracts

- Each module owns one family of objects behind a shared interface; configuration chooses its
  members through `hydra.utils.instantiate`.
- Every value that changes results comes from configuration, never from a constant in code.
- Tensor and array shapes are annotated with jaxtyping.
- Import modules, not names, except from `typing`, `collections.abc`, and `jaxtyping`.
- Library code never imports from `scripts/`.
