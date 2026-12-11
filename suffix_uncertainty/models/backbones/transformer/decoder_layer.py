from typing import NamedTuple

import torch
from jaxtyping import Bool, Float
from torch import nn

from suffix_uncertainty.models.backbones.transformer import attention, feedforward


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
        self.self_attention = attention.Attention(width=width, num_heads=num_heads)
        self.cross_attention_norm = nn.LayerNorm(width)
        self.cross_attention = attention.Attention(width=width, num_heads=num_heads)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = feedforward.FeedForward(width=width, feedforward_width=feedforward_width)

    def cross_keys_values(
        self, memory: Float[torch.Tensor, 'B P D'], *, masks: DecoderLayerMasks
    ) -> attention.KeysValues:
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
        past: attention.KeysValues | None,
        cross: attention.KeysValues,
        attend: Bool[torch.Tensor, 'B 1 1 P'],
        masks: DecoderLayerMasks,
    ) -> tuple[Float[torch.Tensor, 'B T D'], attention.KeysValues]:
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
