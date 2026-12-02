# Configuration Guide

`config/<stage>.yaml` is the top-level configuration of `scripts/<stage>.py`. Its first default is
the stage schema registered by the script, so a misspelled key or a wrong type fails before the run
starts.

## Contracts

- A schema used by one script lives in that script; only groups several scripts share live in the
  library.
- A value with no safe default is `MISSING` in the schema and is set on the command line.
- Each setting is defined once. Shared settings live in a `_defaults.yaml` that the group's files
  compose. A field no code reads is deleted.
- Nest groups in folders by the concern they configure, such as `model/` or `dataset/`, and build
  the objects they choose with `_target_`.
- Never add a node of `${...}` interpolations that copies fields of other groups.
- Stage outputs go to the Hydra run directory under `outputs/`.
