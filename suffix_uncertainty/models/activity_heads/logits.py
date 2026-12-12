import torch
from jaxtyping import Float, Int64

from suffix_uncertainty.data.encoding import events as events_lib


def block_padding(logits: Float[torch.Tensor, '*B V']) -> Float[torch.Tensor, '*B V']:
    """Give PAD, which no model predicts, a logit of minus infinity.

    Args:
        logits: The logits of every token.

    Returns:
        torch.Tensor: The logits, PAD's at minus infinity.
    """
    blocked = torch.zeros(logits.size(dim=-1), dtype=torch.bool, device=logits.device)
    blocked[events_lib.SpecialToken.PAD] = True
    return logits.masked_fill(blocked, -torch.inf)


def sample_softmax(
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
