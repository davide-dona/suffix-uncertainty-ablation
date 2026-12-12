from typing import NamedTuple

import torch
from jaxtyping import Int64

from suffix_uncertainty.models.backbones.lstm import variational_lstm


class DropoutMasks(NamedTuple):
    """The dropout masks of every encoder and decoder layer, each row its own.

    Attributes:
        encoder: The masks of every encoder layer, bottom first.
        decoder: The masks of every decoder layer, bottom first.
    """

    encoder: list[variational_lstm.LayerMasks]
    decoder: list[variational_lstm.LayerMasks]

    def select(self, rows: Int64[torch.Tensor, ' R']) -> 'DropoutMasks':
        """Keep only some rows.

        Args:
            rows: The indices of the rows kept, in the order kept.

        Returns:
            DropoutMasks: The masks of the rows kept.
        """

        def keep(masks: list[variational_lstm.LayerMasks]) -> list[variational_lstm.LayerMasks]:
            return [variational_lstm.LayerMasks(*(mask[rows] for mask in layer)) for layer in masks]

        return DropoutMasks(encoder=keep(self.encoder), decoder=keep(self.decoder))
