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
