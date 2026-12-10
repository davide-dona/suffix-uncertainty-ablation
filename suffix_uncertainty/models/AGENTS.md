# Models Guide

## Interface

Every architecture implements the shared model interface defined in this package, so training and
generation never branch on the architecture. Configuration chooses the architecture with a
`_target_` class path. A trained model is a `pseval.SuffixModel`: its `sample` draws suffixes from
the prefixes and the seed alone.

## Checkpoints

- Weights are saved with safetensors, next to the resolved model configuration that rebuilds them
  and the digest of the task it was trained on.
- Restoring a checkpoint refuses a task whose digest differs from the stored one.
- A checkpoint is loaded only through this package; callers never read the files directly.
- A change to the checkpoint format invalidates old checkpoints. Do not add loaders for old formats.
