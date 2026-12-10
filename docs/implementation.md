# Implementation

This document maps [the experimental plan](plan.md) onto the repository: the modules and classes,
the configuration groups, and what each pipeline stage runs. Repository-wide contracts, such as
the pseval boundary and the checkpoint format, live in the AGENTS.md guides. Result tables and
figures are designed later.

## Where each switch lives

The two switches of the [ablation grid](plan.md#ablation-grid) act in different stages:

- **Aleatoric** is a property of the trained network. The `train` stage chooses the activity head:
  `SoftmaxHead` (off) or `GaussianHead` (on).
- **Epistemic** is a property of sampling only, because dropout is active in training in every
  cell. The `generate` stage chooses whether dropout masks are sampled or switched off.

Hence one trained network serves two cells. For every dataset, backbone, and seed the grid needs
2 training runs, 4 generations, and 4 scorings.

The time head is the same in all four cells: a Gaussian over the standardised inter-event time,
trained with Gaussian negative log-likelihood (NLL). pseval scores inter-event times, so every
cell must sample them, and a point prediction would make every time draw of a network identical.
The aleatoric switch therefore acts on the activity distribution only.

## Repository layout

```text
config/
  train.yaml  generate.yaml  score.yaml
  dataset/          _defaults.yaml, sepsis.yaml, bpic12.yaml, bpic17.yaml, bpic19.yaml
  model/
    _sizes.yaml     widths both backbones share
    backbone/       lstm.yaml, transformer.yaml
    head/           softmax.yaml, gaussian.yaml
  regime/           shared.yaml, original.yaml
    dataset/        per-dataset overrides of the shared regime
  wandb/            default.yaml, disabled.yaml
launch/
  train_grid.sh  generate_grid.sh  score_grid.sh  train_reference.sh
scripts/
  train.py  generate.py  score.py
suffix_uncertainty/
  datasets/
    tokenizer.py    Tokenizer
    scaler.py       Scaler
    features.py     derived time features
    batches.py      Events, PrefixSuffixBatch, PrefixSuffixDataset
  models/
    dropout.py      MaskSchedule, mask sampling
    embedding.py    EventEmbedding
    backbones/
      base.py       Backbone protocol
      lstm.py       VariationalLSTMLayer, VariationalLSTM, LSTMBackbone, LSTMMasks
      transformer.py  TransformerBackbone, TransformerMasks
    heads/
      activity.py   ActivityHead protocol, SoftmaxHead, GaussianHead
      time.py       TimeHead
    model.py        SuffixModel
    adapter.py      TorchSuffixModel
    checkpoint.py   save, load: weights, model configuration, Tokenizer, Scaler
  training/
    regime.py       shared configuration dataclasses of the regime
    optimization.py optimizer and learning-rate schedule
    teacher_forcing.py  teacher-forcing schedule
    selection.py    validation NLL
    loop.py         train
  analysis/         later
```

## Modules

### `datasets/`

The `train` stage fits both encoders below on `Task.train`, before it builds the model, because
the model's sizes depend on them. They are saved with the checkpoint, so `generate` uses the
mapping and scaling the network was trained with and never fits anything.

- `Tokenizer.fit(train, config)` maps each categorical field (activities, resources, categorical
  attributes) to integer ids and back.
- `Scaler.fit(train, config)` standardises numeric attributes and inter-event times, and inverts
  the standardisation of generated inter-event times.
- `PrefixSuffixDataset` turns a split into prefix and suffix tensors and batches them with
  vectorised gathers. Targets cover the full suffix up to `task.max_suffix_length`, unless the
  regime sets a target length.

### `models/`

A model is composed, not subclassed: `SuffixModel(embedding, backbone, activity_head, time_head)`,
each part built from its configuration group. No class exists per grid cell.

- **Masks are values.** `Backbone.sample_masks(rows)` returns one set of masks per row
  (`LSTMMasks`, `TransformerMasks`), and every forward call receives them as an argument; no
  module stores masks. A `MaskSchedule` decides when the decoder redraws them: `per_sequence`
  for every grid model, `per_step` for the reference arm only.
- **`Backbone`** protocol: `sample_masks`, `encode`, `decode` (teacher forced), `start`, `step`,
  `select` (keeps the rows still decoding). The Transformer decodes with a key-value cache.
- **Transformer dropout sites.** No standard exists for variational dropout in Transformers; the
  closest published scheme is BayesFormer ([Sankararaman et al., 2022](https://arxiv.org/abs/2206.00826),
  Section 3.2), which this repository follows. Each row draws one feature mask per site, reused
  at every position and decoding step: on the input embeddings, on each of the query, key, and
  value inputs of every attention layer (three independent masks), and on the feed-forward
  input. The attention weights get no dropout, because a new decoding step adds weights no
  earlier mask covers, so they would need fresh masks at every step. The docstrings of
  `TransformerBackbone` and `TransformerMasks` name these sites and cite BayesFormer.
- **`ActivityHead`** protocol: `loss(features, targets)` and `sampling_logits(features)`.
  - `SoftmaxHead`: cross-entropy; samples from the softmax of the logits.
  - `GaussianHead`: a mean and a log-variance per logit, the log-variance clamped to [-6, 6]
    so that the variance neither vanishes nor overflows. Given `M = 30` logit vectors
    `z_1, ..., z_M` drawn from these Gaussians, the loss is the negative log of the mean softmax
    probability of the target `y`, `log M - logsumexp_m log softmax(z_m)[y]`, as in Equation 2
    of the U-ED-LSTM paper. Sampling draws one logit vector, then a token from its softmax. The
    bounds and `M` are those of the U-ED-LSTM code, and every model uses them, the reference arm
    included, so they live in `model/head/gaussian.yaml`.
- **`SuffixModel.generate(prefixes, *, num_samples, max_steps, epistemic)`** draws suffixes. With
  `epistemic` off it passes no masks.
- **`TorchSuffixModel`** implements `pseval.SuffixModel`. It is seeded once at construction,
  because `sample` takes no seed, and converts generated tensors into `pseval.Forecast`s.

### `training/`

- `regime.py` holds the dataclasses of the regime group: optimizer, learning-rate schedule,
  teacher forcing, target length, and stopping budget.
- `selection.py` computes the teacher-forced validation NLL of activities and inter-event times.
  It selects the checkpoint of every model, the reference arm included, because it does not
  depend on how the model samples and so serves both epistemic cells of a network. It runs
  with dropout off, so it scores one deterministic network, and with a fixed seed for the
  Gaussian head's logit draws, so two validations of the same weights give the same NLL.
- `loop.py`: `train(...)` yields step and validation records, keeps the checkpoint with the lowest
  validation NLL, and stops early.

## Configuration

Each training run composes one file from each group: `dataset`, `model/backbone`, `model/head`,
and `regime`.

- `regime/shared.yaml` is the [shared training setup](plan.md#shared-training-setup), with
  per-dataset overrides in `regime/dataset/`. It trains with full teacher forcing: every
  decoder step reads the true previous event.
- `regime/original.yaml` is the reference arm's regime. Its values are taken from the U-ED-LSTM
  paper and its public code, cited per value in the file. The reference arm runs as
  `model/backbone=lstm model/head=gaussian regime=original model.backbone.decoder_masks=per_step`.

## Stages

Each run of a stage handles one dataset and one model. What a stage reads and writes is in
[`scripts/AGENTS.md`](../scripts/AGENTS.md); this table gives what one run chooses.

| Stage | One run chooses |
| --- | --- |
| `train.py` | `dataset`, `model/backbone`, `model/head`, `regime`, `seed` |
| `generate.py` | `train_dir`, `epistemic`, `num_samples`, `seed` |
| `score.py` | `generate_dir`, `workers` |

The `generate` stage derives the model name it passes to `pseval.generate` from the stored model
configuration and the `epistemic` flag, such as `lstm-gaussian-mc`.

Outputs go to `outputs/train/<dataset>/<backbone>-<head>-<regime>/<seed>/`, generations to
`<train_dir>/generate/<epistemic>/`, and scores to `<generate_dir>/score/`.

## Launching

The scripts in `launch/` start many runs of one stage, each still one dataset and one model.
They only call `scripts/<stage>.py` with Hydra multirun (`-m`) and hold no logic of their own.
A full run trains every configuration with 3 seeds, `seed=0,1,2`.

- `train_grid.sh` sweeps `dataset`, `model/backbone`, `model/head`, and `seed` under
  `regime=shared`.
- `train_reference.sh` sweeps `dataset` and `seed` for the reference arm.
- `generate_grid.sh` runs `generate` with `epistemic=true` and `epistemic=false` for every
  training directory under `outputs/train/`.
- `score_grid.sh` runs `score` for every generation directory.

## Logging

The `train` stage logs to Weights & Biases (W&B). `train(...)` yields step and validation
records and never imports W&B; `scripts/train.py` opens the run and logs each record. The run
is named after the training output directory, so a W&B run and a checkpoint match one to one.
The `wandb` group chooses the project and the mode; `wandb=disabled` turns logging off for
smoke runs.

## Sources

The code is ported, not imported, from two earlier implementations:

- pseval's deleted neural baselines (`git show 95caddc:baselines/...` in `pseval`): the codec,
  split here into `Tokenizer` and `Scaler`, the LSTM and Transformer backbones, the pseval
  adapter, and the Gaussian-head loss.
- `improper-suffix-metrics/src/possible_futures/models/lstm.py`: `VariationalLSTMLayer` and
  masks passed as values.
