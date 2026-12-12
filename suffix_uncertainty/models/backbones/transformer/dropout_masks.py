from typing import NamedTuple

import torch
from jaxtyping import Float, Int64

from suffix_uncertainty.models.backbones.transformer import decoder_layer, encoder_layer


# The dropout sites of BayesFormer: Sankararaman et al. (2022), "BayesFormer: Transformer with
# Uncertainty Estimation", Section 3.2.
class DropoutMasks(NamedTuple):
    """The variational dropout masks of the Transformer, at these sites: the input embeddings,
    the query, key, and value inputs of every attention, and the input of every feed-forward
    block. Each row has one mask per site, reused at every position and decoding step. The
    attention weights get no dropout: a new decoding step adds weights no earlier mask covers.

    Attributes:
        prefix_embedding: The mask on the embedded prefix events.
        suffix_embedding: The mask on the embedded decoder inputs.
        encoder: The masks of every encoder layer.
        decoder: The masks of every decoder layer.
    """

    prefix_embedding: Float[torch.Tensor, 'B D']
    suffix_embedding: Float[torch.Tensor, 'B D']
    encoder: list[encoder_layer.EncoderLayerMasks]
    decoder: list[decoder_layer.DecoderLayerMasks]

    def select(self, rows: Int64[torch.Tensor, ' R']) -> 'DropoutMasks':
        """Keep only some rows.

        Args:
            rows: The indices of the rows kept, in the order kept.

        Returns:
            DropoutMasks: The masks of the rows kept.
        """
        return DropoutMasks(
            prefix_embedding=self.prefix_embedding[rows],
            suffix_embedding=self.suffix_embedding[rows],
            encoder=[
                encoder_layer.EncoderLayerMasks(*(mask[rows] for mask in layer))
                for layer in self.encoder
            ],
            decoder=[
                decoder_layer.DecoderLayerMasks(*(mask[rows] for mask in layer))
                for layer in self.decoder
            ],
        )
