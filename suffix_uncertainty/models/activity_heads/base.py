from typing import Protocol

import torch
from jaxtyping import Float, Int64


class ActivityHead(Protocol):
    """Predicts the distribution of the next activity token from the decoder features: the
    aleatoric switch."""

    def loss(
        self,
        features: Float[torch.Tensor, 'K D'],
        targets: Int64[torch.Tensor, ' K'],
        *,
        generator: torch.Generator | None,
    ) -> Float[torch.Tensor, ' K']:
        """The negative log-likelihood of every target.

        Args:
            features: The decoder features of every scored position.
            targets: The activity token at every scored position.
            generator: The source of any randomness of the loss, the global one when None.

        Returns:
            torch.Tensor: The negative log-likelihood of every target.
        """
        ...

    def sample(
        self, features: Float[torch.Tensor, 'B D'], *, generator: torch.Generator | None
    ) -> Int64[torch.Tensor, ' B']:
        """Sample one activity token per row.

        Args:
            features: The decoder features of every row.
            generator: The source of randomness, the global one when None.

        Returns:
            torch.Tensor: The sampled tokens.
        """
        ...

    def most_likely(self, features: Float[torch.Tensor, 'B D']) -> Int64[torch.Tensor, ' B']:
        """The token the head favours at every row, ignoring any uncertainty of its logits.

        Args:
            features: The decoder features of every row.

        Returns:
            torch.Tensor: The token with the highest (mean) logit.
        """
        ...
