# Experimental plan

The U-ED-LSTM was proposed for probabilistic suffix prediction without an ablation of the two
uncertainties it models, and it was evaluated with an improper framework. `pseval` already fixes
the evaluation. This repository fixes the issues within the originally proposed model and runs the
missing ablation: it tests whether explicitly modelling epistemic and aleatoric uncertainty gives a
better predictive distribution over suffixes, as measured by proper scoring rules on the four
pseval benchmarks.

The design has three parts:

1. an ablation grid over the two uncertainties;
2. two backbones on which the whole grid runs;
3. one training setup shared by every model.

## Ablation grid

Each model switches the two uncertainty components on or off independently, giving a 2x2 grid:

| | Aleatoric on | Aleatoric off |
| --- | --- | --- |
| **Epistemic on** | Full U-ED-LSTM | Epistemic only |
| **Epistemic off** | Aleatoric only | Softmax baseline |

- **Epistemic component.** Dropout masks stay active while sampling suffixes (MC dropout), so
  every suffix comes from a slightly different network. Switching it off removes the masks while
  sampling only. Dropout stays active during training in every cell, because it also regularises
  the model, and removing it would confound the uncertainty with the regularisation.
- **Aleatoric component.** A second head predicts a variance for every logit. Sampling first
  draws a logit vector from these Gaussians and then a token from its softmax, and the loss is
  the negative log of the target's softmax probability averaged over sampled logit vectors
  (learned loss attenuation, Equation 2 of the paper). Switching it off removes the variance
  head, so the loss is plain cross-entropy on the logits.

The U-ED-LSTM draws each token from the softmax of the noisy logits, not their argmax (Algorithm 1,
line 20 of the paper). With both components off, the model is therefore a deterministic network
trained with cross-entropy that samples each token from its softmax: the "both off" cell is the
softmax baseline, which needs no separate model.

## Backbones

The whole grid runs on two backbones, an LSTM and a Transformer, each guarding against a different
objection:

- **LSTM.** This is the architecture the U-ED-LSTM paper proposes. Without it, the ablation would
  not test the model as published, and MC dropout and loss attenuation could be argued to suit the
  LSTM only.
- **Transformer.** Without it, a win for the softmax baseline could be blamed on a weak backbone.

A finding that holds on both backbones does not depend on the architecture.

## Shared training setup

Every model in both grids uses the same training setup, so that a difference between cells comes
from the uncertainty components alone. The setup changes three things relative to the U-ED-LSTM
paper, and all apply to every cell before any grid runs:

1. **Hyperparameters.** The original training regime undertrains the models. Better
   hyperparameters can be found in `pseval` and in `suffix_uncertainty`.
2. **Dropout.** Both backbones use variational dropout: every sampled suffix keeps one set of
   dropout masks for its whole rollout, encoder and decoder alike, so each suffix comes from one
   sampled network, which is what epistemic uncertainty means. The original U-ED-LSTM keeps one
   mask per sequence in the encoder but uses naive dropout in the decoder, drawing new masks at
   every step (Algorithm 1, line 11), although its text claims variational dropout throughout. Our
   reimplementation in `improper-suffix-metrics` copies this and must be changed. The LSTM keeps
   its masks in `DropoutMasks`; the Transformer takes its masks as an argument in the same way,
   since standard `nn.Dropout` with a key-value cache would draw new masks at every step. Fixed
   masks also keep the key-value cache consistent: the cached keys and values of earlier
   positions were computed under the same network that decodes the next token.
3. **Context length.** The original objective mismatches training and inference, because the
   context length is limited during inference. Fixing this removes "the model is undertrained or
   mistrained" as an explanation of the results.

These changes could be read as weakening the U-ED-LSTM. To rule this out, a reference arm outside
the grid trains the full U-ED-LSTM as published: its original hyperparameters, naive dropout in
the decoder, and its original context handling. It reads the same preprocessed benchmarks and
input features as every other model, so it differs from the grid's full U-ED-LSTM in these three
settings only. If the full U-ED-LSTM under the shared setup scores better than this arm, the
ablation compares against a stronger U-ED-LSTM, not a weaker one.

Every model with the aleatoric component, the reference arm included, trains it with the loss the
paper states, defined in the [ablation grid](#ablation-grid). The paper's public code instead
averages the cross-entropy of each sampled logit vector. Since the log-sum-exp is convex, that
average is lowest when every variance is zero, so it drives each variance to its lower bound and
leaves the aleatoric component almost switched off.

## References

- `pseval/baseline` and `/Users/donny/GitHub/improper-suffix-metrics` for our models.
- Mustroph, Kunkler, Rinderle-Ma, "An Uncertainty-Aware ED-LSTM for Probabilistic Suffix
  Prediction" ([arXiv:2505.21339v2](https://arxiv.org/html/2505.21339v2)), and its code at
  <https://github.com/ProbabilisticSuffixPredictionLab/Probabilistic_Suffix_Prediction_U-ED-LSTM_pub>.
