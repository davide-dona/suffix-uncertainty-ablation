from collections.abc import Sequence

import torch
from jaxtyping import Float, Int64
from torch import nn

from suffix_uncertainty.data.encoding import events as events_lib


class PrefixEmbedding(nn.Module):
    """Embeds every channel of a prefix event: its activity, resource, time, and attributes.

    Row 0 of every table is padding, embedded as zeros.
    """

    def __init__(
        self,
        *,
        vocabulary_size: int,
        resource_vocabulary_size: int,
        categorical_vocabulary_sizes: Sequence[int],
        num_numeric_attributes: int,
        activity_dim: int,
        resource_dim: int,
        attribute_dim: int,
        width: int,
    ) -> None:
        """
        Args:
            vocabulary_size: The number of activity tokens.
            resource_vocabulary_size: The rows of the resource table.
            categorical_vocabulary_sizes: The rows of every categorical attribute's table.
            num_numeric_attributes: The number of numeric attributes, `N`.
            activity_dim: The width of an activity embedding.
            resource_dim: The width of a resource embedding.
            attribute_dim: The width of a categorical attribute's embedding.
            width: The width of an embedded event, `D`.
        """
        super().__init__()
        self.activities = nn.Embedding(vocabulary_size, activity_dim, padding_idx=0)
        self.resources = nn.Embedding(resource_vocabulary_size, resource_dim, padding_idx=0)
        self.categorical = nn.ModuleList(
            nn.Embedding(size, attribute_dim, padding_idx=0)
            for size in categorical_vocabulary_sizes
        )
        # The time is one scalar; a numeric attribute is two, its value and whether it is present.
        self.projection = nn.Linear(
            in_features=activity_dim
            + resource_dim
            + 1
            + attribute_dim * len(categorical_vocabulary_sizes)
            + 2 * num_numeric_attributes,
            out_features=width,
        )

    def forward(self, events: events_lib.Events) -> Float[torch.Tensor, 'B P D']:
        """Embed every event.

        Args:
            events: `[B, P]` the events.

        Returns:
            torch.Tensor: The embedding of every event.
        """
        channels = [
            self.activities(events.tokens),
            self.resources(events.resources),
            events.times.unsqueeze(dim=-1),  # [B, P] -> [B, P, 1]
            *(
                embedding(events.categorical[..., column])
                for column, embedding in enumerate(self.categorical)
            ),
            events.numeric,
            events.present,
        ]
        return self.projection(torch.cat(channels, dim=-1))


class SuffixEmbedding(nn.Module):
    """Embeds what the decoder reads of an event: its activity and its time."""

    def __init__(self, *, vocabulary_size: int, activity_dim: int, width: int) -> None:
        """
        Args:
            vocabulary_size: The number of activity tokens.
            activity_dim: The width of an activity embedding.
            width: The width of an embedded event, `D`.
        """
        super().__init__()
        self.activities = nn.Embedding(vocabulary_size, activity_dim, padding_idx=0)
        self.projection = nn.Linear(in_features=activity_dim + 1, out_features=width)

    def forward(
        self, tokens: Int64[torch.Tensor, '*B'], times: Float[torch.Tensor, '*B']
    ) -> Float[torch.Tensor, '*B D']:
        """Embed every event.

        Args:
            tokens: The activity tokens.
            times: The encoded times.

        Returns:
            torch.Tensor: The embedding of every event.
        """
        return self.projection(
            torch.cat([self.activities(tokens), times.unsqueeze(dim=-1)], dim=-1)
        )
