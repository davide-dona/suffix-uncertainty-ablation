from collections.abc import Sequence

import pseval
import torch

from suffix_uncertainty.data import collation
from suffix_uncertainty.data.encoding import codec as codec_lib
from suffix_uncertainty.models import dropout, network


class TorchSuffixModel(pseval.SuffixModel):
    """A trained network as pseval samples it: prefixes in, named suffixes in minutes out.

    The model owns its randomness: `sample` takes no seed, so the model holds a generator seeded
    once, and its samples depend on the prefixes and that seed alone.
    """

    def __init__(
        self,
        suffix_network: network.SuffixNetwork,
        codec: codec_lib.Codec,
        *,
        sampling: dropout.Sampling,
        max_steps: int,
        seed: int,
        device: torch.device,
    ) -> None:
        """
        Args:
            suffix_network: The trained network, on `device`.
            codec: The codec the network was trained with.
            sampling: `mc_dropout` samples dropout masks per suffix, `deterministic` switches
                dropout off: the epistemic switch.
            max_steps: The most events a suffix holds, the task's `max_suffix_length`.
            seed: The seed of the model's samples.
            device: The device the network is on.
        """
        self.suffix_network = suffix_network
        self.codec = codec
        self.sampling = sampling
        self.max_steps = max_steps
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def sample(self, prefixes: Sequence[pseval.Prefix], num_samples: int) -> list[pseval.Forecast]:
        """Sample suffixes for a batch of prefixes.

        Args:
            prefixes: The observed prefixes.
            num_samples: Suffixes per prefix.

        Returns:
            list[pseval.Forecast]: Forecast `i` answers `prefixes[i]` with `num_samples` suffixes.
        """
        batch = collation.Prefixes.pad([self.codec.encode(prefix) for prefix in prefixes])
        sampled = self.suffix_network.sample_suffixes(
            batch.to(self.device),
            num_samples=num_samples,
            max_steps=self.max_steps,
            sampling=self.sampling,
            generator=self.generator,
        )
        names = self.codec.activity_names(sampled.tokens.cpu().numpy())  # [B, S, L]
        minutes = self.codec.inter_event_minutes(sampled.times.cpu().numpy())  # [B, S, L]
        lengths = sampled.lengths.cpu().numpy()  # [B, S]
        return [
            pseval.Forecast.from_padded(
                prefix_ref=pseval.PrefixRef.of(prefix),
                activities=names[row],
                inter_event_minutes=minutes[row],
                lengths=lengths[row],
            )
            for row, prefix in enumerate(prefixes)
        ]
