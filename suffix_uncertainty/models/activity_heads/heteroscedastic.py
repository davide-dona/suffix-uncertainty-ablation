import math

import torch
from jaxtyping import Float, Int64
from torch import nn

from suffix_uncertainty.models.activity_heads import logits as logits_lib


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
        mean = logits_lib.block_padding(self.mean(features))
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
        return logits_lib.sample_softmax(logits=logits.squeeze(dim=0), generator=generator)

    def most_likely(self, features: Float[torch.Tensor, 'B D']) -> Int64[torch.Tensor, ' B']:
        """The token with the highest mean logit at every row.

        Args:
            features: The decoder features of every row.

        Returns:
            torch.Tensor: The tokens.
        """
        return logits_lib.block_padding(self.mean(features)).argmax(dim=-1)
