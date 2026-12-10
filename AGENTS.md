# Suffix Uncertainty Ablation

## Objective

TODO: state the research question, the models compared, and the tasks.

## Layout

| Folder | Responsibility |
| --- | --- |
| `suffix_uncertainty/` | The importable library: model inputs, models, training, analysis. |
| `scripts/` | One Hydra entry point per pipeline stage. |
| `config/` | The Hydra configuration of every stage. |

The tasks, their splits, test generation, and scoring come from
[pseval](https://github.com/davide-dona/pseval), a dependency. This repository never redefines them.



## Task Routing

Read the most specific guide before changing files in its scope.

| Task | Guide |
| --- | --- |
| Library layout and shared contracts | [`suffix_uncertainty/AGENTS.md`](suffix_uncertainty/AGENTS.md) |
| Model interface and checkpoints | [`suffix_uncertainty/models/AGENTS.md`](suffix_uncertainty/models/AGENTS.md) |
| Pipeline stages and artifact handoffs | [`scripts/AGENTS.md`](scripts/AGENTS.md) |
| Hydra configuration | [`config/AGENTS.md`](config/AGENTS.md) |
