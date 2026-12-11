import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int64
from torch import nn

from suffix_uncertainty.models import dropout


class KeysValues(NamedTuple):
    """The keys and values one attention reads, split across heads.

    Attributes:
        keys: The key of every source position.
        values: The value of every source position.
    """

    keys: Float[torch.Tensor, 'B H S Dh']
    values: Float[torch.Tensor, 'B H S Dh']

    def select(self, rows: Int64[torch.Tensor, ' R']) -> 'KeysValues':
        """Keep only some rows.

        Args:
            rows: The indices of the rows kept, in the order kept.

        Returns:
            KeysValues: The keys and values of the rows kept.
        """
        return KeysValues(keys=self.keys[rows], values=self.values[rows])

    def extend(self, later: 'KeysValues') -> 'KeysValues':
        """Append the keys and values of later positions.

        Concatenation, rather than writing into a preallocated cache, keeps the cache usable
        under autograd, as training without teacher forcing needs.

        Args:
            later: The keys and values of the positions appended.

        Returns:
            KeysValues: The keys and values of every position.
        """
        return KeysValues(
            keys=torch.cat([self.keys, later.keys], dim=2),
            values=torch.cat([self.values, later.values], dim=2),
        )


class EncoderLayerMasks(NamedTuple):
    """The dropout masks of one encoder layer, one row per sequence.

    Attributes:
        query: The mask on the input of the self-attention queries.
        key: The mask on the input of the self-attention keys.
        value: The mask on the input of the self-attention values.
        feedforward: The mask on the input of the feed-forward block.
    """

    query: Float[torch.Tensor, 'B D']
    key: Float[torch.Tensor, 'B D']
    value: Float[torch.Tensor, 'B D']
    feedforward: Float[torch.Tensor, 'B D']


class DecoderLayerMasks(NamedTuple):
    """The dropout masks of one decoder layer, one row per sequence.

    Attributes:
        self_query: The mask on the input of the self-attention queries.
        self_key: The mask on the input of the self-attention keys.
        self_value: The mask on the input of the self-attention values.
        cross_query: The mask on the input of the cross-attention queries.
        cross_key: The mask on the encoded prefix the cross-attention keys read.
        cross_value: The mask on the encoded prefix the cross-attention values read.
        feedforward: The mask on the input of the feed-forward block.
    """

    self_query: Float[torch.Tensor, 'B D']
    self_key: Float[torch.Tensor, 'B D']
    self_value: Float[torch.Tensor, 'B D']
    cross_query: Float[torch.Tensor, 'B D']
    cross_key: Float[torch.Tensor, 'B D']
    cross_value: Float[torch.Tensor, 'B D']
    feedforward: Float[torch.Tensor, 'B D']


# The dropout sites of BayesFormer: Sankararaman et al. (2022), "BayesFormer: Transformer with
# Uncertainty Estimation", Section 3.2.
class DropoutMasks(NamedTuple):
    """The variational dropout masks of the Transformer, at these sites: the input embeddings,
    the query, key, and value inputs of every attention, and the input of every feed-forward
    block. Each row has one mask per site, reused at every position and decoding step. The
    attention weights get no dropout: a new decoding step adds weights no earlier mask covers.

    Attributes:
        prefix_embedding: The mask on the embedded prefix events.
        suffix_embedding: The mask on the embedded decoder inputs.
        encoder: The masks of every encoder layer.
        decoder: The masks of every decoder layer.
    """

    prefix_embedding: Float[torch.Tensor, 'B D']
    suffix_embedding: Float[torch.Tensor, 'B D']
    encoder: list[EncoderLayerMasks]
    decoder: list[DecoderLayerMasks]

    def select(self, rows: Int64[torch.Tensor, ' R']) -> 'DropoutMasks':
        """Keep only some rows.

        Args:
            rows: The indices of the rows kept, in the order kept.

        Returns:
            DropoutMasks: The masks of the rows kept.
        """
        return DropoutMasks(
            prefix_embedding=self.prefix_embedding[rows],
            suffix_embedding=self.suffix_embedding[rows],
            encoder=[EncoderLayerMasks(*(mask[rows] for mask in layer)) for layer in self.encoder],
            decoder=[DecoderLayerMasks(*(mask[rows] for mask in layer)) for layer in self.decoder],
        )


class Attention(nn.Module):
    """Multi-head attention whose query, key, and value inputs each pass their own dropout mask."""

    def __init__(self, *, width: int, num_heads: int) -> None:
        """
        Args:
            width: The width attended at, `D`.
            num_heads: The number of heads `D` is split into.
        """
        super().__init__()
        self.num_heads = num_heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def keys_values(
        self,
        source: Float[torch.Tensor, 'B S D'],
        *,
        key_mask: Float[torch.Tensor, 'B D'],
        value_mask: Float[torch.Tensor, 'B D'],
    ) -> KeysValues:
        """Project the source positions to keys and values.

        Args:
            source: The positions attended over.
            key_mask: The dropout mask on the input of the keys.
            value_mask: The dropout mask on the input of the values.

        Returns:
            KeysValues: The keys and values.
        """
        return KeysValues(
            keys=self._split_heads(self.key(dropout.apply_mask(values=source, mask=key_mask))),
            values=self._split_heads(
                self.value(dropout.apply_mask(values=source, mask=value_mask))
            ),
        )

    def forward(
        self,
        queries: Float[torch.Tensor, 'B T D'],
        keys_values: KeysValues,
        *,
        query_mask: Float[torch.Tensor, 'B D'],
        attend: Bool[torch.Tensor, 'B 1 1 S'] | None = None,
        causal: bool = False,
    ) -> Float[torch.Tensor, 'B T D']:
        """Attend from every query position over the source positions.

        Args:
            queries: The attending positions.
            keys_values: The source positions.
            query_mask: The dropout mask on the input of the queries.
            attend: True where a source position may be attended to, None for every position.
            causal: Whether each query position attends only to itself and earlier positions,
                which needs as many queries as keys.

        Returns:
            torch.Tensor: The attended features.
        """
        batch_size, length, width = queries.shape
        attended = F.scaled_dot_product_attention(
            query=self._split_heads(
                self.query(dropout.apply_mask(values=queries, mask=query_mask))
            ),
            key=keys_values.keys,
            value=keys_values.values,
            attn_mask=attend,
            is_causal=causal,
        )  # [B, H, T, Dh]
        merged = attended.transpose(1, 2).reshape(batch_size, length, width)  # -> [B, T, D]
        return self.output(merged)

    def _split_heads(
        self, projected: Float[torch.Tensor, 'B S D']
    ) -> Float[torch.Tensor, 'B H S Dh']:
        """Split the features of every position across the attention heads.

        Args:
            projected: The projected features of every position.

        Returns:
            torch.Tensor: The features of every head and position.
        """
        batch_size, length, width = projected.shape
        # [B, S, D] -> [B, S, H, Dh] -> [B, H, S, Dh]
        return projected.view(batch_size, length, self.num_heads, -1).transpose(1, 2)


class FeedForward(nn.Module):
    """The position-wise two-layer perceptron of a Transformer layer."""

    def __init__(self, *, width: int, feedforward_width: int) -> None:
        """
        Args:
            width: The width of its input and output, `D`.
            feedforward_width: The width of its hidden layer.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, feedforward_width), nn.ReLU(), nn.Linear(feedforward_width, width)
        )

    def forward(
        self, hidden: Float[torch.Tensor, 'B T D'], *, mask: Float[torch.Tensor, 'B D']
    ) -> Float[torch.Tensor, 'B T D']:
        """Transform every position.

        Args:
            hidden: The features of every position.
            mask: The dropout mask on the input.

        Returns:
            torch.Tensor: The transformed features.
        """
        return self.layers(dropout.apply_mask(values=hidden, mask=mask))


class EncoderLayer(nn.Module):
    """A pre-norm encoder layer: self-attention over the prefix events, then feed-forward."""

    def __init__(self, *, width: int, num_heads: int, feedforward_width: int) -> None:
        """
        Args:
            width: The width of every position, `D`.
            num_heads: The number of attention heads.
            feedforward_width: The width of the feed-forward hidden layer.
        """
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = Attention(width=width, num_heads=num_heads)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = FeedForward(width=width, feedforward_width=feedforward_width)

    def forward(
        self,
        hidden: Float[torch.Tensor, 'B P D'],
        *,
        attend: Bool[torch.Tensor, 'B 1 1 P'],
        masks: EncoderLayerMasks,
    ) -> Float[torch.Tensor, 'B P D']:
        """Run the layer over the prefix events.

        Args:
            hidden: The features of every prefix position.
            attend: True at the real prefix events.
            masks: The dropout masks of the layer.

        Returns:
            torch.Tensor: The features after the layer.
        """
        normed = self.attention_norm(hidden)
        keys_values = self.attention.keys_values(
            source=normed, key_mask=masks.key, value_mask=masks.value
        )
        hidden = hidden + self.attention(
            queries=normed, keys_values=keys_values, query_mask=masks.query, attend=attend
        )
        return hidden + self.feedforward(
            hidden=self.feedforward_norm(hidden), mask=masks.feedforward
        )


class DecoderLayer(nn.Module):
    """A pre-norm decoder layer: causal self-attention over the decoder inputs, cross-attention
    over the encoded prefix, then feed-forward."""

    def __init__(self, *, width: int, num_heads: int, feedforward_width: int) -> None:
        """
        Args:
            width: The width of every position, `D`.
            num_heads: The number of attention heads.
            feedforward_width: The width of the feed-forward hidden layer.
        """
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(width)
        self.self_attention = Attention(width=width, num_heads=num_heads)
        self.cross_attention_norm = nn.LayerNorm(width)
        self.cross_attention = Attention(width=width, num_heads=num_heads)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = FeedForward(width=width, feedforward_width=feedforward_width)

    def cross_keys_values(
        self, memory: Float[torch.Tensor, 'B P D'], *, masks: DecoderLayerMasks
    ) -> KeysValues:
        """Project the encoded prefix to the keys and values the cross-attention reads.

        Args:
            memory: The encoded prefix events.
            masks: The dropout masks of the layer.

        Returns:
            KeysValues: The keys and values.
        """
        return self.cross_attention.keys_values(
            source=memory, key_mask=masks.cross_key, value_mask=masks.cross_value
        )

    def forward(
        self,
        hidden: Float[torch.Tensor, 'B T D'],
        *,
        past: KeysValues | None,
        cross: KeysValues,
        attend: Bool[torch.Tensor, 'B 1 1 P'],
        masks: DecoderLayerMasks,
    ) -> tuple[Float[torch.Tensor, 'B T D'], KeysValues]:
        """Run the layer over the decoder positions that follow `past`.

        Args:
            hidden: The features of the new decoder positions.
            past: The self-attention keys and values of the earlier positions, None when
                `hidden` starts the suffix, in which case the positions attend causally.
            cross: The cross-attention keys and values of the encoded prefix.
            attend: True at the real prefix events.
            masks: The dropout masks of the layer.

        Returns:
            The features after the layer, and the self-attention keys and values of every
            position so far.
        """
        normed = self.self_attention_norm(hidden)
        keys_values = self.self_attention.keys_values(
            source=normed, key_mask=masks.self_key, value_mask=masks.self_value
        )
        if past is not None:
            keys_values = past.extend(keys_values)
        hidden = hidden + self.self_attention(
            queries=normed,
            keys_values=keys_values,
            query_mask=masks.self_query,
            causal=past is None,
        )
        hidden = hidden + self.cross_attention(
            queries=self.cross_attention_norm(hidden),
            keys_values=cross,
            query_mask=masks.cross_query,
            attend=attend,
        )
        hidden = hidden + self.feedforward(
            hidden=self.feedforward_norm(hidden), mask=masks.feedforward
        )
        return hidden, keys_values


class EncodedPrefixes(NamedTuple):
    """The encoder's output.

    Attributes:
        memory: The encoded prefix events.
        attend: True at the real prefix events.
        lengths: The number of real events of every prefix.
    """

    memory: Float[torch.Tensor, 'B P D']
    attend: Bool[torch.Tensor, 'B 1 1 P']
    lengths: Int64[torch.Tensor, ' B']


class DecoderState(NamedTuple):
    """What the decoder carries from one step to the next: its key-value cache.

    Attributes:
        cross: Every layer's cross-attention keys and values of the encoded prefix.
        past: Every layer's self-attention keys and values of the steps taken, None before the
            first step.
        attend: True at the real prefix events.
        positions: The position in the case of the next decoder input.
    """

    cross: list[KeysValues]
    past: list[KeysValues] | None
    attend: Bool[torch.Tensor, 'B 1 1 P']
    positions: Int64[torch.Tensor, ' B']

    def select(self, rows: Int64[torch.Tensor, ' R']) -> 'DecoderState':
        """Keep only some rows.

        Args:
            rows: The indices of the rows kept, in the order kept.

        Returns:
            DecoderState: The state of the rows kept.
        """
        return DecoderState(
            cross=[keys_values.select(rows) for keys_values in self.cross],
            past=None
            if self.past is None
            else [keys_values.select(rows) for keys_values in self.past],
            attend=self.attend[rows],
            positions=self.positions[rows],
        )


class TransformerBackbone(nn.Module):
    """A pre-norm Transformer encoder-decoder over the positions of the case: the prefix events
    sit at positions 0 to `P - 1`, and the decoder input `t`, starting from the last prefix event,
    at position `P - 1 + t`. Decoding step by step reads a key-value cache, which the dropout
    masks keep consistent: the cached keys and values were computed under the same network that
    decodes the next step."""

    def __init__(
        self,
        *,
        width: int,
        num_layers: int,
        num_heads: int,
        feedforward_width: int,
        dropout: float,
    ) -> None:
        """
        Args:
            width: The width of the embedded events and of every position, `D`.
            num_layers: The layers of the encoder and of the decoder.
            num_heads: The number of attention heads.
            feedforward_width: The width of every feed-forward hidden layer.
            dropout: The probability of dropping a feature at every dropout site.
        """
        super().__init__()
        self.width = width
        self.dropout = dropout
        sizes = {'width': width, 'num_heads': num_heads, 'feedforward_width': feedforward_width}
        self.encoder_layers = nn.ModuleList(EncoderLayer(**sizes) for _ in range(num_layers))
        self.encoder_norm = nn.LayerNorm(width)
        self.decoder_layers = nn.ModuleList(DecoderLayer(**sizes) for _ in range(num_layers))
        self.decoder_norm = nn.LayerNorm(width)

    def sample_masks(
        self, rows: int, *, sampling: dropout.Sampling, generator: torch.Generator | None
    ) -> DropoutMasks:
        """Sample one mask per row and dropout site.

        Args:
            rows: The number of rows.
            sampling: `mc_dropout` samples the masks, `deterministic` gives masks of ones.
            generator: The source of randomness, the global one when None.

        Returns:
            DropoutMasks: The masks.
        """
        rate = self.dropout if sampling is dropout.Sampling.mc_dropout else 0.0
        device = self.encoder_norm.weight.device

        def mask() -> Float[torch.Tensor, 'B D']:
            return dropout.sample_mask(
                rows, self.width, rate=rate, device=device, generator=generator
            )

        return DropoutMasks(
            prefix_embedding=mask(),
            suffix_embedding=mask(),
            encoder=[
                EncoderLayerMasks(*(mask() for _ in EncoderLayerMasks._fields))
                for _ in self.encoder_layers
            ],
            decoder=[
                DecoderLayerMasks(*(mask() for _ in DecoderLayerMasks._fields))
                for _ in self.decoder_layers
            ],
        )

    def encode(
        self,
        prefixes: Float[torch.Tensor, 'B P D'],
        lengths: Int64[torch.Tensor, ' B'],
        *,
        masks: DropoutMasks,
    ) -> EncodedPrefixes:
        """Encode the prefix events, each attending to the real events of its prefix.

        Args:
            prefixes: The embedded events, padding past each length.
            lengths: The number of real events of every prefix.
            masks: The dropout masks.

        Returns:
            EncodedPrefixes: The encoded prefixes.
        """
        positions = torch.arange(prefixes.size(dim=1), device=prefixes.device)
        attend = positions < lengths.unsqueeze(dim=1)  # [B, P]
        attend = attend[:, None, None, :]  # [B, P] -> [B, 1, 1, P]
        hidden = prefixes + _sinusoids(
            positions=positions.expand(len(lengths), -1), width=self.width
        )
        hidden = dropout.apply_mask(values=hidden, mask=masks.prefix_embedding)
        for layer, layer_masks in zip(self.encoder_layers, masks.encoder, strict=True):
            hidden = layer(hidden=hidden, attend=attend, masks=layer_masks)
        return EncodedPrefixes(memory=self.encoder_norm(hidden), attend=attend, lengths=lengths)

    def decode(
        self, inputs: Float[torch.Tensor, 'B T D'], encoded: EncodedPrefixes, *, masks: DropoutMasks
    ) -> Float[torch.Tensor, 'B T D']:
        """Run every decoder step at once, under a causal mask.

        Args:
            inputs: The embedded input of every step.
            encoded: The encoded prefixes.
            masks: The dropout masks.

        Returns:
            torch.Tensor: The features of every step.
        """
        state = self.start(encoded=encoded, masks=masks)
        hidden, _ = self._decode(inputs=inputs, state=state, masks=masks)
        return hidden

    def start(self, encoded: EncodedPrefixes, *, masks: DropoutMasks) -> DecoderState:
        """The decoder state before the first step: the projected prefix and an empty cache.

        Args:
            encoded: The encoded prefixes.
            masks: The dropout masks.

        Returns:
            DecoderState: The state.
        """
        return DecoderState(
            cross=[
                layer.cross_keys_values(memory=encoded.memory, masks=layer_masks)
                for layer, layer_masks in zip(self.decoder_layers, masks.decoder, strict=True)
            ],
            past=None,
            attend=encoded.attend,
            positions=encoded.lengths - 1,
        )

    def step(
        self, inputs: Float[torch.Tensor, 'B D'], state: DecoderState, *, masks: DropoutMasks
    ) -> tuple[Float[torch.Tensor, 'B D'], DecoderState]:
        """Take one decoder step, reading and extending the key-value cache.

        Args:
            inputs: The embedded input of every row.
            state: The decoder state.
            masks: The dropout masks.

        Returns:
            The features of the step and the next state.
        """
        hidden, state = self._decode(inputs=inputs.unsqueeze(dim=1), state=state, masks=masks)
        return hidden.squeeze(dim=1), state

    def _decode(
        self, inputs: Float[torch.Tensor, 'B T D'], state: DecoderState, *, masks: DropoutMasks
    ) -> tuple[Float[torch.Tensor, 'B T D'], DecoderState]:
        """Run the decoder over the `T` steps that follow `state`.

        Args:
            inputs: The embedded input of every step.
            state: The decoder state.
            masks: The dropout masks.

        Returns:
            The features of every step and the state after them.
        """
        steps = torch.arange(inputs.size(dim=1), device=inputs.device)
        positions = state.positions.unsqueeze(dim=1) + steps  # [B, 1] + [T] -> [B, T]
        hidden = dropout.apply_mask(
            values=inputs + _sinusoids(positions=positions, width=self.width),
            mask=masks.suffix_embedding,
        )
        past = []
        for layer, layer_masks, cross, layer_past in zip(
            self.decoder_layers,
            masks.decoder,
            state.cross,
            state.past or [None] * len(self.decoder_layers),
            strict=True,
        ):
            hidden, keys_values = layer(
                hidden=hidden, past=layer_past, cross=cross, attend=state.attend, masks=layer_masks
            )
            past.append(keys_values)
        next_state = DecoderState(
            cross=state.cross,
            past=past,
            attend=state.attend,
            positions=state.positions + inputs.size(dim=1),
        )
        return self.decoder_norm(hidden), next_state


def _sinusoids(
    positions: Int64[torch.Tensor, 'B T'], *, width: int
) -> Float[torch.Tensor, 'B T D']:
    """The sinusoidal encoding of positions.

    Args:
        positions: The position of every element.
        width: The width of the encoding, `D`, even.

    Returns:
        torch.Tensor: Sines in the even channels and cosines in the odd ones.
    """
    # Section 3.5 of Vaswani et al. (2017), "Attention Is All You Need".
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=positions.device) * (-math.log(10_000.0) / width)
    )  # [D / 2]
    angles = positions.unsqueeze(dim=-1).float() * frequencies  # [B, T, 1] * [D / 2]
    # [B, T, D / 2, 2] -> [B, T, D], sine and cosine interleaved
    return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(start_dim=-2)
