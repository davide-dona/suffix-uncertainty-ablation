import torch
from jaxtyping import Float
from torch import nn

from suffix_uncertainty.models import dropout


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
