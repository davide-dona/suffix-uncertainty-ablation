import torch
import torch.nn.functional as F
from jaxtyping import Float, Int64
from torch import nn

from suffix_uncertainty.models.activity_heads import logits as logits_lib


class SoftmaxHead(nn.Module):
    """One logit per token, trained with cross-entropy and sampled from its softmax."""

    def __init__(self, *, width: int, vocabulary_size: int) -> None:
        """
        Args:
            width: The width of the decoder features, `D`.
            vocabulary_size: The number of activity tokens, `V`.
        """
        super().__init__()
        self.logits = nn.Linear(width, vocabulary_size)

    def _logits(self, features: Float[torch.Tensor, '*B D']) -> Float[torch.Tensor, '*B V']:
        """The logit of every token, PAD's at minus infinity.

        Args:
            features: The decoder features.

        Returns:
            torch.Tensor: The logits.
        """
        return logits_lib.block_padding(self.logits(features))

    def loss(
        self,
        features: Float[torch.Tensor, 'K D'],
        targets: Int64[torch.Tensor, ' K'],
        *,
        generator: torch.Generator | None,
    ) -> Float[torch.Tensor, ' K']:
        """The cross-entropy of every target.

        Args:
            features: The decoder features of every scored position.
            targets: The activity token at every scored position.
            generator: Unused: the loss is deterministic.

        Returns:
            torch.Tensor: The negative log-likelihood of every target.
        """
        return F.cross_entropy(self._logits(features), targets, reduction='none')

    def sample(
        self, features: Float[torch.Tensor, 'B D'], *, generator: torch.Generator | None
    ) -> Int64[torch.Tensor, ' B']:
        """Sample one token per row from the softmax of its logits.

        Args:
            features: The decoder features of every row.
            generator: The source of randomness, the global one when None.

        Returns:
            torch.Tensor: The sampled tokens.
        """
        return logits_lib.sample_softmax(logits=self._logits(features), generator=generator)

    def most_likely(self, features: Float[torch.Tensor, 'B D']) -> Int64[torch.Tensor, ' B']:
        """The token with the highest logit at every row.

        Args:
            features: The decoder features of every row.

        Returns:
            torch.Tensor: The tokens.
        """
        return self._logits(features).argmax(dim=-1)
