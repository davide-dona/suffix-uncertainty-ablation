from typing import NamedTuple

import torch
from jaxtyping import Bool, Float
from torch import nn

from suffix_uncertainty.models.backbones.transformer import attention, feedforward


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
        self.attention = attention.Attention(width=width, num_heads=num_heads)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = feedforward.FeedForward(width=width, feedforward_width=feedforward_width)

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
