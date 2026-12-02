# Suffix Uncertainty Ablation

## Objective

TODO: state the research question, the models compared, and the benchmarks.

## Layout

| Folder | Responsibility |
| --- | --- |
| `suffix_uncertainty/` | The importable library: datasets, models, training, evaluation. |
| `scripts/` | One Hydra entry point per pipeline stage. |
| `config/` | The Hydra configuration of every stage. |

## Safety and Correctness

- Do not run training, full generation, or full evaluation locally. Use small, disposable CPU
  checks instead.
- Never select checkpoints or tune inference settings on the test split. Training and model
  selection use train and validation data only.
- Generation depends only on the observed prefix. Never expose the true suffix to a sampling path.
- Do not add retrocompatibility for superseded names, configuration fields, artifact formats, or
  checkpoint formats. Require the current contract.
- Do not hand edit generated run artifacts.

## Style

- Four-space indentation, single quotes, 100-character lines, type hints, `snake_case` names, and
  `PascalCase` classes. Ruff is the formatting and linting authority.
- Annotate tensor and array shapes with jaxtyping.
- Do not add repository tests unless Davide asks for them. Put disposable checks under `tmp/` and
  remove them afterward.
- Validate with `uv run ruff check .` and `uv run ruff format --check .`.

## Task Routing

Read the most specific guide before changing files in its scope.

| Task | Guide |
| --- | --- |
| Library layout and shared contracts | [`suffix_uncertainty/AGENTS.md`](suffix_uncertainty/AGENTS.md) |
| Model interface and checkpoints | [`suffix_uncertainty/models/AGENTS.md`](suffix_uncertainty/models/AGENTS.md) |
| Pipeline stages and artifact handoffs | [`scripts/AGENTS.md`](scripts/AGENTS.md) |
| Hydra configuration | [`config/AGENTS.md`](config/AGENTS.md) |
