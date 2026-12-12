from typing import NamedTuple

import torch
from jaxtyping import Bool, Float, Int64
from torch import nn

from suffix_uncertainty.models import dropout
from suffix_uncertainty.models.backbones.transformer import (
    attention,
    decoder_layer,
    dropout_masks,
    encoder_layer,
    positional_encoding,
)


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

    cross: list[attention.KeysValues]
    past: list[attention.KeysValues] | None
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
        self.encoder_layers = nn.ModuleList(
            encoder_layer.EncoderLayer(**sizes) for _ in range(num_layers)
        )
        self.encoder_norm = nn.LayerNorm(width)
        self.decoder_layers = nn.ModuleList(
            decoder_layer.DecoderLayer(**sizes) for _ in range(num_layers)
        )
        self.decoder_norm = nn.LayerNorm(width)

    def sample_masks(
        self, rows: int, *, sampling: dropout.Sampling, generator: torch.Generator | None
    ) -> dropout_masks.DropoutMasks:
        """Sample one mask per row and dropout site.

        Args:
            rows: The number of rows.
            sampling: `mc_dropout` samples the masks, `deterministic` gives masks of ones.
            generator: The source of randomness, the global one when None.

        Returns:
            dropout_masks.DropoutMasks: The masks.
        """
        rate = self.dropout if sampling is dropout.Sampling.mc_dropout else 0.0
        device = self.encoder_norm.weight.device

        def mask() -> Float[torch.Tensor, 'B D']:
            return dropout.sample_mask(
                rows, self.width, rate=rate, device=device, generator=generator
            )

        return dropout_masks.DropoutMasks(
            prefix_embedding=mask(),
            suffix_embedding=mask(),
            encoder=[
                encoder_layer.EncoderLayerMasks(
                    *(mask() for _ in encoder_layer.EncoderLayerMasks._fields)
                )
                for _ in self.encoder_layers
            ],
            decoder=[
                decoder_layer.DecoderLayerMasks(
                    *(mask() for _ in decoder_layer.DecoderLayerMasks._fields)
                )
                for _ in self.decoder_layers
            ],
        )

    def encode(
        self,
        prefixes: Float[torch.Tensor, 'B P D'],
        lengths: Int64[torch.Tensor, ' B'],
        *,
        masks: dropout_masks.DropoutMasks,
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
        hidden = prefixes + positional_encoding.sinusoids(
            positions=positions.expand(len(lengths), -1), width=self.width
        )
        hidden = dropout.apply_mask(values=hidden, mask=masks.prefix_embedding)
        for layer, layer_masks in zip(self.encoder_layers, masks.encoder, strict=True):
            hidden = layer(hidden=hidden, attend=attend, masks=layer_masks)
        return EncodedPrefixes(memory=self.encoder_norm(hidden), attend=attend, lengths=lengths)

    def decode(
        self,
        inputs: Float[torch.Tensor, 'B T D'],
        encoded: EncodedPrefixes,
        *,
        masks: dropout_masks.DropoutMasks,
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

    def start(self, encoded: EncodedPrefixes, *, masks: dropout_masks.DropoutMasks) -> DecoderState:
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
        self,
        inputs: Float[torch.Tensor, 'B D'],
        state: DecoderState,
        *,
        masks: dropout_masks.DropoutMasks,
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
        self,
        inputs: Float[torch.Tensor, 'B T D'],
        state: DecoderState,
        *,
        masks: dropout_masks.DropoutMasks,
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
            values=inputs + positional_encoding.sinusoids(positions=positions, width=self.width),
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
