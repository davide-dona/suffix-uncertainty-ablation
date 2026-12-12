# Models Guide

## Network

A `SuffixNetwork` composes five parts, each built from configuration with `_target_`:

| Part | Role |
| --- | --- |
| `PrefixEmbedding` | Embeds every channel of a prefix event. |
| `SuffixEmbedding` | Embeds the activity token and time a decoder step reads. |
| backbone | Encodes the prefix and decodes the suffix: `LSTMBackbone` or `TransformerBackbone`. |
| activity head | Predicts the next activity: `SoftmaxHead` or `HeteroscedasticHead` of `activity_heads/`, the aleatoric switch. Both implement the `ActivityHead` protocol of `activity_heads/base.py`. |
| `TimeHead` | A Gaussian over the encoded time before the next event, in every model. |

The decoder starts from the last prefix event and emits one event per step until EOS. Every
backbone implements the `Backbone` protocol of `backbones/base.py`, so the network never branches
on the architecture: `decode` runs every teacher-forced step at once, and `start` and `step`
decode one step at a time. Both paths must give the same features.

Each backbone is a subpackage of `backbones/` with one layout: a module per building block,
`dropout_masks.py` for the masks of every dropout site, and `backbone.py` for the class that
implements the protocol.

The loss is the mean activity NLL plus the mean time NLL plus `weight_penalty` times the sum of the
squared parameters, all computed by `SuffixNetwork.loss`.

## Dropout

Dropout masks are values: `sample_masks` draws one mask per row and site, and every call receives
them, so no module stores masks. `Sampling.deterministic` gives masks of ones, which is the
epistemic switch.

- **LSTM.** Variational dropout on the gate inputs and the hidden state of every layer.
- **Transformer.** The sites of BayesFormer (Sankararaman et al., 2022, Section 3.2): the input
  embeddings, the query, key, and value inputs of every attention, and the input of every
  feed-forward block. The attention weights get no dropout, because each decoding step adds
  weights that no earlier mask covers. One mask set per rollout also keeps the key-value cache
  consistent: the cached keys and values were computed under the network that decodes the next
  step.

`MaskSchedule.per_rollout` keeps one mask set for a suffix's whole rollout. `per_step` redraws the
masks at every sampling step, as the original U-ED-LSTM does in its decoder; only that model uses
it, and it changes generation only.

## Sampling

A trained network becomes a `pseval.SuffixModel` through `adapter.TorchSuffixModel`, which fixes
the `Sampling`. Its `sample` takes no seed, so the model owns a generator seeded once at
construction, and its draws depend on the prefixes and that seed alone. Rows that emit EOS leave the
batch at every step.

## Checkpoints

- A checkpoint holds the weights, saved with safetensors, the fitted `Codec`, the digest of the
  task the network was trained on, and the resolved model configuration as a plain dictionary.
- This package saves and loads checkpoint files but never rebuilds the network, because that needs
  `hydra.utils.instantiate`. Loading returns the weights, the `Codec`, and the stored dictionary;
  the script instantiates the network from the dictionary and loads the weights into it.
- Loading refuses a task whose digest differs from the stored one.
- Checkpoint files are read and written only through this package; scripts never open them
  directly.
- A change to the checkpoint format invalidates old checkpoints. Do not add loaders for old formats.
