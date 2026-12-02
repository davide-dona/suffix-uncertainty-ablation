# Models Guide

## Interface

Every architecture implements the shared model interface defined in this package, so training and
evaluation never branch on the architecture. Configuration chooses the architecture with a
`_target_` class path.

## Checkpoints

- Weights are saved with safetensors, next to the resolved model configuration that rebuilds them.
- A checkpoint is loaded only through this package; callers never read the files directly.
- A change to the checkpoint format invalidates old checkpoints. Do not add loaders for old formats.
