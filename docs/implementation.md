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
scripts/
  train.py  generate.py  score.py
suffix_uncertainty/
  datasets/
    codec.py        Codec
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
    checkpoint.py   save, load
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

- `Codec.fit(train, config)` encodes activities, resources, case and event attributes, and times,
  fitted on `Task.train` only.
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
- **`ActivityHead`** protocol: `loss(features, targets)` and `sampling_logits(features)`.
  - `SoftmaxHead`: cross-entropy; samples from the softmax of the logits.
  - `GaussianHead`: a mean and a log-variance per logit. Given `M` logit vectors
    `z_1, ..., z_M` drawn from these Gaussians, the loss is the negative log of the mean softmax
    probability of the target `y`, `log M - logsumexp_m log softmax(z_m)[y]`, as in the U-ED-LSTM
    paper. Sampling draws one logit vector, then a token from its softmax.
- **`SuffixModel.generate(prefixes, *, num_samples, max_steps, epistemic)`** draws suffixes. With
  `epistemic` off it passes no masks.
- **`TorchSuffixModel`** implements `pseval.SuffixModel`. It is seeded once at construction,
  because `sample` takes no seed, and converts generated tensors into `pseval.Forecast`s.

### `training/`

- `regime.py` holds the dataclasses of the regime group: optimizer, learning-rate schedule,
  teacher forcing, number of logit samples `M`, target length, and stopping budget.
- `selection.py` computes the teacher-forced validation NLL of activities and inter-event times.
  It selects the checkpoint of every model, the reference arm included, because it does not
  depend on how the model samples and so serves both epistemic cells of a network.
- `loop.py`: `train(...)` yields step and validation records, keeps the checkpoint with the lowest
  validation NLL, and stops early.

## Configuration

Each training run composes one file from each group: `dataset`, `model/backbone`, `model/head`,
and `regime`.

- `regime/shared.yaml` is the [shared training setup](plan.md#shared-training-setup), with
  per-dataset overrides in `regime/dataset/`.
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

## Sources

The code is ported, not imported, from two earlier implementations:

- pseval's deleted neural baselines (`git show 95caddc:baselines/...` in `pseval`): the codec,
  the LSTM and Transformer backbones, the pseval adapter, and the Gaussian-head loss.
- `improper-suffix-metrics/src/possible_futures/models/lstm.py`: `VariationalLSTMLayer` and
  masks passed as values.
