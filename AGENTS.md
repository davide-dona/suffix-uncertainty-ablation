# Suffix Uncertainty Ablation

## Objective

The U-ED-LSTM (Mustroph, Kunkler, Rinderle-Ma, [arXiv:2505.21339v2](https://arxiv.org/html/2505.21339v2))
predicts a distribution over the suffix of a running case, the events that will follow its prefix.
It models two uncertainties at once and was never ablated. This repository asks whether explicitly
modelling epistemic and aleatoric uncertainty gives a better predictive distribution over suffixes,
measured by proper scoring rules on the four [pseval](https://github.com/davide-dona/pseval) tasks:
sepsis, bpic12, bpic17, and bpic19.

## Ablation grid

Each model switches the two uncertainty components on or off independently, giving a 2x2 grid:

| | Aleatoric on | Aleatoric off |
| --- | --- | --- |
| **Epistemic on** | Full | Epistemic only |
| **Epistemic off** | Aleatoric only | Softmax baseline |

- **Epistemic switch.** MC dropout: the dropout masks stay active while sampling suffixes, so every
  suffix comes from a slightly different network. The switch acts at generation only
  (`sampling=mc_dropout` or `sampling=deterministic`). Dropout stays on during training in every
  cell, because removing it would confound the uncertainty with the regularisation. Hence one
  trained network serves two cells.
- **Aleatoric switch.** A heteroscedastic head predicts a Gaussian over every logit. Sampling draws
  a logit vector, then a token from its softmax. The loss is the negative log of the target's
  softmax probability averaged over sampled logit vectors (Equation 2 of the paper), not the
  average cross-entropy of the paper's public code, which drives every variance to its lower
  bound. Switching it off leaves a softmax head trained with cross-entropy. The switch acts at
  training (`model/activity_head=heteroscedastic` or `softmax`).

Both off is a deterministic network that samples each token from its softmax: the softmax baseline.

The whole grid runs on two backbones. The LSTM is the architecture the paper proposes, so the
ablation tests the model as published. The Transformer rules out blaming a win of the softmax
baseline on a weak backbone.

## Training setups

Every grid model uses the improved setup (`setup=improved`), so that a difference between cells
comes from the uncertainty components alone. It differs from the paper's setup in three ways:

1. Hyperparameters from pseval's neural baselines, since the paper's setup undertrains.
2. Variational dropout in both backbones: every sampled suffix keeps one set of masks for its whole
   rollout, encoder and decoder alike, so it comes from one sampled network.
3. Training on whole suffixes, as they are sampled, instead of the first 5 events of each.

The original U-ED-LSTM is trained outside the grid with the paper's setup (`setup=original`): its
hyperparameters, decoder masks redrawn at every sampling step, and 5 target events. It reads the
same tasks and features, so it differs from the grid's full LSTM cell in these three settings
only. If the full LSTM cell scores better, the ablation compares against a stronger U-ED-LSTM, not
a weaker one.

## Layout

| Folder | Responsibility |
| --- | --- |
| `suffix_uncertainty/` | The data encoding, models, and training of the ablation. |
| `scripts/` | One Hydra entry point per pipeline stage: train, generate, score. |
| `config/` | The Hydra configuration of every stage. |
| `launch/` | Hydra multirun sweeps that start every run of one stage. |

pseval owns the tasks, their splits, test generation, and scoring.

## Task Routing

Read the most specific guide before changing files in its scope.

| Task | Guide |
| --- | --- |
| Package layout and shared contracts | [`suffix_uncertainty/AGENTS.md`](suffix_uncertainty/AGENTS.md) |
| Model architectures, dropout, and checkpoints | [`suffix_uncertainty/models/AGENTS.md`](suffix_uncertainty/models/AGENTS.md) |
| Pipeline stages, outputs, and launching | [`scripts/AGENTS.md`](scripts/AGENTS.md) |
| Hydra configuration | [`config/AGENTS.md`](config/AGENTS.md) |
