import enum
from typing import NamedTuple

import torch
from jaxtyping import Float, Int64


class SpecialToken(enum.IntEnum):
    """The activity tokens reserved ahead of the task's activities."""

    # Fills the shorter sequences of a batch up to the longest; no model predicts it.
    PAD = 0
    # Ends a suffix: the decoder emits it when it predicts the case is over.
    EOS = 1


class Events(NamedTuple):
    """The encoded events of one case, or of a batch of sequences padded with zeros.

    Attributes:
        tokens: The activity token of every event.
        resources: The resource row of every event, 0 for padding and 1 for an unseen resource.
        times: The standardised log1p of the minutes before every event.
        categorical: The row of every categorical attribute, coded like `resources`.
        numeric: The standardised numeric attributes, 0 where missing.
        present: 1 where a numeric attribute has a value, 0 where it is missing.
    """

    tokens: Int64[torch.Tensor, '*B L']
    resources: Int64[torch.Tensor, '*B L']
    times: Float[torch.Tensor, '*B L']
    categorical: Int64[torch.Tensor, '*B L C']
    numeric: Float[torch.Tensor, '*B L N']
    present: Float[torch.Tensor, '*B L N']

    def to(self, device: torch.device) -> 'Events':
        """Move every field to a device.

        Args:
            device: The device moved to.

        Returns:
            Events: The same events, on `device`.
        """
        return Events(*(field.to(device) for field in self))
