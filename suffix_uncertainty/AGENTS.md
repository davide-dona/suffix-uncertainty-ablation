# Package Guide

`suffix_uncertainty/` holds all logic of the experiment. Scripts choose what to build from
configuration; the package computes.

## Areas

| Area | Responsibility |
| --- | --- |
| `data/` | Loading a task, prefix-suffix datasets, and padded batches. `data/encoding/` holds the `Codec` fitted on the train split, one module per channel kind, and the `Events` it produces. |
| `models/` | The `SuffixNetwork`, its backbones (`backbones/`, one subpackage per architecture), activity heads (`activity_heads/`), and time head, the pseval adapter, and checkpoints. |
| `training/` | The training settings, the loop, and validation. |

Read [`models/AGENTS.md`](models/AGENTS.md) before working on models.

## Data

- The `Codec` encodes every channel of an event: the activity token, the resource, the
  categorical and numeric attributes a task config names, features derived from the timestamps,
  and the time since the previous event. Case attributes are repeated on every event.
- Activity tokens put PAD (never predicted) and EOS (predicted, ends a suffix) ahead of pseval's
  vocabulary, which already ends in `UNK`.
- Times and log-scaled attributes pass through log1p, then are standardised on the train split.
  The encoded time is both the decoder's input and the time head's target.
- `PrefixSuffixBatch.targets(length)` gives the suffix then EOS. With a length, it holds exactly
  that many positions, EOS past the end of the case, and only real events carry a time target.

## Training

- The loop only trains: forward, loss, backward, a clipped gradient, and an AdamW step, with the
  learning rate set from the schedule every step. Validation, logging, checkpointing, and early
  stopping happen in the hooks the train script passes in.
- Training is counted in epochs, with one validation after each. The validation NLL, teacher
  forced with masks off, reads the whole validation split and alone selects the checkpoint and
  stops training early. pseval's validation metrics run under both `Sampling` values every
  `metrics_interval` epochs, on a subset of `validation_prefixes` prefixes drawn from the run's
  seed, and are reported only.
- Teacher forcing draws one flag per decoder step, shared by the batch. A step that is not forced
  reads the most likely token and the mean time predicted at the step before.

## The pseval Boundary

- pseval owns the tasks, their splits, test generation, and every metric. Splitting, filtering,
  and scoring are never reimplemented here.
- Use only pseval's public API, the names `pseval/__init__.py` exports. Never touch a private member.

## Shared Contracts

- Code here never imports `hydra` or `omegaconf` and never takes a configuration object. It takes
  plain arguments, or a plain dataclass such as `training.setup.Setup`.
- Every value that changes results comes from configuration, never from a constant in code.
- Tensor and array shapes are annotated with jaxtyping.
- Import modules, not names, except from `typing`, `collections.abc`, and `jaxtyping`.
- Code in `suffix_uncertainty/` never imports from `scripts/`.
