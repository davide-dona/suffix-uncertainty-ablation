import enum

import torch
from jaxtyping import Float


class Sampling(enum.StrEnum):
    """Whether suffixes are sampled with dropout masks: the epistemic switch.

    Member names are their values, because Hydra reads an enum by member name.
    """

    # Every suffix comes from its own sampled network.
    mc_dropout = enum.auto()
    # Every suffix comes from the one deterministic network, without dropout.
    deterministic = enum.auto()


class MaskSchedule(enum.StrEnum):
    """When the decoder draws new dropout masks while sampling a suffix.

    Member names are their values, because Hydra reads an enum by member name.
    """

    # One set of masks for the whole rollout, encoder and decoder alike: variational dropout.
    per_rollout = enum.auto()
    # New decoder masks at every step, as the original U-ED-LSTM samples (naive dropout).
    per_step = enum.auto()


def sample_mask(
    *size: int, rate: float, device: torch.device, generator: torch.Generator | None
) -> Float[torch.Tensor, '...']:
    """Sample a dropout mask: every feature kept with probability `1 - rate` and scaled by
    `1 / (1 - rate)`, dropped otherwise.

    Args:
        size: The shape of the mask, rows first.
        rate: The probability of dropping a feature; 0 gives a mask of ones.
        device: The device the mask is on.
        generator: The source of randomness, the global one when None.

    Returns:
        torch.Tensor: The mask.
    """
    keep = torch.rand(size, device=device, generator=generator) >= rate
    return keep.float() / (1.0 - rate)


def apply_mask(
    values: Float[torch.Tensor, 'B T D'], mask: Float[torch.Tensor, 'B D']
) -> Float[torch.Tensor, 'B T D']:
    """Drop the same features of a row at every position.

    Args:
        values: The features of every row and position.
        mask: The mask of every row.

    Returns:
        torch.Tensor: The masked features.
    """
    return values * mask.unsqueeze(dim=1)
