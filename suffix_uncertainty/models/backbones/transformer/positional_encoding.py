import math

import torch
from jaxtyping import Float, Int64


def sinusoids(positions: Int64[torch.Tensor, 'B T'], *, width: int) -> Float[torch.Tensor, 'B T D']:
    """The sinusoidal encoding of positions.

    Args:
        positions: The position of every element.
        width: The width of the encoding, `D`, even.

    Returns:
        torch.Tensor: Sines in the even channels and cosines in the odd ones.
    """
    # Section 3.5 of Vaswani et al. (2017), "Attention Is All You Need".
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=positions.device) * (-math.log(10_000.0) / width)
    )  # [D / 2]
    angles = positions.unsqueeze(dim=-1).float() * frequencies  # [B, T, 1] * [D / 2]
    # [B, T, D / 2, 2] -> [B, T, D], sine and cosine interleaved
    return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(start_dim=-2)
