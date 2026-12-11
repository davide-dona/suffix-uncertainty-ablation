import math
from typing import Protocol

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int64
from torch import nn

from suffix_uncertainty.data import codec as codec_lib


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
        return _block_padding(self.logits(features))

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
        return _sample_softmax(logits=self._logits(features), generator=generator)

    def most_likely(self, features: Float[torch.Tensor, 'B D']) -> Int64[torch.Tensor, ' B']:
        """The token with the highest logit at every row.

        Args:
            features: The decoder features of every row.

        Returns:
            torch.Tensor: The tokens.
        """
        return self._logits(features).argmax(dim=-1)


# Heteroscedastic logits as in Kendall and Gal (2017), "What Uncertainties Do We Need in Bayesian
# Deep Learning for Computer Vision?", Section 3.3.
class HeteroscedasticHead(nn.Module):
    """A Gaussian over every logit: a mean, the best guess, and a variance, how unsure the
    model is of it. Each sample of these Gaussians is a plausible logit
    vector, whose softmax is a plausible next-token distribution."""

    def __init__(
        self,
        *,
        width: int,
        vocabulary_size: int,
        num_logit_samples: int,
        min_log_variance: float,
        max_log_variance: float,
    ) -> None:
        """
        Args:
            width: The width of the decoder features, `D`.
            vocabulary_size: The number of activity tokens, `V`.
            num_logit_samples: The logit vectors sampled per position in the loss, `M`.
            min_log_variance: The lower bound of every log-variance, so it does not vanish.
            max_log_variance: The upper bound of every log-variance, so it does not overflow.
        """
        super().__init__()
        self.mean = nn.Linear(width, vocabulary_size)
        self.log_variance = nn.Linear(width, vocabulary_size)
        self.num_logit_samples = num_logit_samples
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance

    def _sample_logits(
        self,
        features: Float[torch.Tensor, '*B D'],
        *,
        num_samples: int,
        generator: torch.Generator | None,
    ) -> Float[torch.Tensor, 'M *B V']:
        """Sample logit vectors as the mean plus standard normal noise scaled by the standard
        deviation, so that gradients reach both.

        Args:
            features: The decoder features.
            num_samples: The number of logit vectors per row, `M`.
            generator: The source of randomness, the global one when None.

        Returns:
            torch.Tensor: The sampled logit vectors, sample after sample.
        """
        mean = _block_padding(self.mean(features))
        log_variance = self.log_variance(features).clamp(
            min=self.min_log_variance, max=self.max_log_variance
        )
        noise = torch.randn((num_samples, *mean.shape), device=mean.device, generator=generator)
        return mean + (0.5 * log_variance).exp() * noise

    def loss(
        self,
        features: Float[torch.Tensor, 'K D'],
        targets: Int64[torch.Tensor, ' K'],
        *,
        generator: torch.Generator | None,
    ) -> Float[torch.Tensor, ' K']:
        """The negative log of the target's softmax probability averaged over `M` sampled logit
        vectors, `log M - logsumexp_m log softmax(z_m)[y]`.

        Args:
            features: The decoder features of every scored position.
            targets: The activity token at every scored position.
            generator: The source of the logit samples, the global one when None.

        Returns:
            torch.Tensor: The negative log-likelihood of every target.
        """
        # Equation 2 of Mustroph et al. (2025), arXiv:2505.21339v2.
        logits = self._sample_logits(
            features=features, num_samples=self.num_logit_samples, generator=generator
        )  # [M, K, V]
        index = targets.expand(self.num_logit_samples, -1).unsqueeze(dim=-1)  # [K] -> [M, K, 1]
        target_log_probabilities = logits.log_softmax(dim=-1).gather(dim=-1, index=index)
        return math.log(self.num_logit_samples) - target_log_probabilities.squeeze(
            dim=-1
        ).logsumexp(dim=0)

    def sample(
        self, features: Float[torch.Tensor, 'B D'], *, generator: torch.Generator | None
    ) -> Int64[torch.Tensor, ' B']:
        """Sample one token per row in two stages: a logit vector from the Gaussians, then a
        token from that vector's softmax.

        Args:
            features: The decoder features of every row.
            generator: The source of randomness, the global one when None.

        Returns:
            torch.Tensor: The sampled tokens.
        """
        logits = self._sample_logits(features=features, num_samples=1, generator=generator)
        return _sample_softmax(logits=logits.squeeze(dim=0), generator=generator)

    def most_likely(self, features: Float[torch.Tensor, 'B D']) -> Int64[torch.Tensor, ' B']:
        """The token with the highest mean logit at every row.

        Args:
            features: The decoder features of every row.

        Returns:
            torch.Tensor: The tokens.
        """
        return _block_padding(self.mean(features)).argmax(dim=-1)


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


def _block_padding(logits: Float[torch.Tensor, '*B V']) -> Float[torch.Tensor, '*B V']:
    """Give PAD, which no model predicts, a logit of minus infinity.

    Args:
        logits: The logits of every token.

    Returns:
        torch.Tensor: The logits, PAD's at minus infinity.
    """
    blocked = torch.zeros(logits.size(dim=-1), dtype=torch.bool, device=logits.device)
    blocked[codec_lib.SpecialToken.PAD] = True
    return logits.masked_fill(blocked, -torch.inf)


def _sample_softmax(
    logits: Float[torch.Tensor, 'B V'], *, generator: torch.Generator | None
) -> Int64[torch.Tensor, ' B']:
    """Sample one token per row from the softmax of its logits.

    Args:
        logits: The logits of every row.
        generator: The source of randomness, the global one when None.

    Returns:
        torch.Tensor: The sampled tokens.
    """
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1, generator=generator).squeeze(
        dim=-1
    )
