import torch
from jaxtyping import Float
from torch import nn


class TimeHead(nn.Module):
    """A Gaussian over the encoded time before the next event, trained with its negative
    log-likelihood."""

    def __init__(self, *, width: int, min_log_variance: float, max_log_variance: float) -> None:
        """
        Args:
            width: The width of the decoder features, `D`.
            min_log_variance: The lower bound of the log-variance, so it does not vanish.
            max_log_variance: The upper bound of the log-variance, so it does not overflow.
        """
        super().__init__()
        # The mean and the log-variance.
        self.gaussian = nn.Linear(width, 2)
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance

    def _mean_and_log_variance(
        self, features: Float[torch.Tensor, '*B D']
    ) -> tuple[Float[torch.Tensor, '*B'], Float[torch.Tensor, '*B']]:
        """The mean and the clamped log-variance of the Gaussian of every row.

        Args:
            features: The decoder features.

        Returns:
            The mean and the log-variance of every row.
        """
        mean, log_variance = self.gaussian(features).unbind(dim=-1)
        return mean, log_variance.clamp(min=self.min_log_variance, max=self.max_log_variance)

    def loss(
        self, features: Float[torch.Tensor, 'K D'], targets: Float[torch.Tensor, ' K']
    ) -> Float[torch.Tensor, ' K']:
        """The Gaussian negative log-likelihood of every target, without its constant.

        Args:
            features: The decoder features of every timed position.
            targets: The encoded time at every timed position.

        Returns:
            torch.Tensor: The negative log-likelihood of every target.
        """
        mean, log_variance = self._mean_and_log_variance(features)
        return 0.5 * ((targets - mean).square() * (-log_variance).exp() + log_variance)

    def sample(
        self, features: Float[torch.Tensor, 'B D'], *, generator: torch.Generator | None
    ) -> Float[torch.Tensor, ' B']:
        """Sample one encoded time per row.

        Args:
            features: The decoder features of every row.
            generator: The source of randomness, the global one when None.

        Returns:
            torch.Tensor: The sampled times.
        """
        mean, log_variance = self._mean_and_log_variance(features)
        noise = torch.randn(mean.shape, device=mean.device, generator=generator)
        return mean + (0.5 * log_variance).exp() * noise

    def mean(self, features: Float[torch.Tensor, 'B D']) -> Float[torch.Tensor, ' B']:
        """The mean encoded time of every row.

        Args:
            features: The decoder features of every row.

        Returns:
            torch.Tensor: The means.
        """
        mean, _ = self._mean_and_log_variance(features)
        return mean
