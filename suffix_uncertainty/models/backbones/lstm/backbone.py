from typing import NamedTuple

import torch
from jaxtyping import Float, Int64
from torch import nn

from suffix_uncertainty.models import dropout
from suffix_uncertainty.models.backbones.lstm import dropout_masks, variational_lstm


class DecoderState(NamedTuple):
    """What the decoder carries from one step to the next.

    Attributes:
        encoded: The encoder's summary of the prefix, which the first step starts from.
        layers: Every decoder layer's state, None before the first step.
    """

    encoded: variational_lstm.LSTMState
    layers: list[variational_lstm.LSTMState] | None

    def select(self, rows: Int64[torch.Tensor, ' R']) -> 'DecoderState':
        """Keep only some rows.

        Args:
            rows: The indices of the rows kept, in the order kept.

        Returns:
            DecoderState: The state of the rows kept.
        """
        return DecoderState(
            encoded=self.encoded.select(rows),
            layers=None if self.layers is None else [state.select(rows) for state in self.layers],
        )


class LSTMBackbone(nn.Module):
    """The encoder-decoder LSTM of the U-ED-LSTM. The encoder summarises every prefix in the top
    layer's final state. The decoder's first step starts its bottom layer from that summary and
    every upper layer from the state the layer below reaches; later steps continue every layer
    from its own state."""

    def __init__(self, *, width: int, num_layers: int, dropout: float) -> None:
        """
        Args:
            width: Width of the embedded events and of every state, `D`.
            num_layers: Layers of the encoder and of the decoder.
            dropout: The probability of dropping a gate input or hidden feature.
        """
        super().__init__()
        self.width = width
        self.dropout = dropout
        self.encoder = variational_lstm.VariationalLSTM(width=width, num_layers=num_layers)
        self.decoder = variational_lstm.VariationalLSTM(width=width, num_layers=num_layers)

    def sample_masks(
        self, rows: int, *, sampling: dropout.Sampling, generator: torch.Generator | None
    ) -> dropout_masks.DropoutMasks:
        """Sample one mask per row on the gate inputs and hidden states of every layer.

        Args:
            rows: The number of rows.
            sampling: `mc_dropout` samples the masks, `deterministic` gives masks of ones.
            generator: The source of randomness, the global one when None.

        Returns:
            dropout_masks.DropoutMasks: The masks.
        """
        rate = self.dropout if sampling is dropout.Sampling.mc_dropout else 0.0
        return dropout_masks.DropoutMasks(
            encoder=self.encoder.sample_masks(rows=rows, rate=rate, generator=generator),
            decoder=self.decoder.sample_masks(rows=rows, rate=rate, generator=generator),
        )

    def encode(
        self,
        prefixes: Float[torch.Tensor, 'B P D'],
        lengths: Int64[torch.Tensor, ' B'],
        *,
        masks: dropout_masks.DropoutMasks,
    ) -> variational_lstm.LSTMState:
        """Summarise every prefix, each layer keeping its state over the padding.

        Args:
            prefixes: The embedded events, padding past each length.
            lengths: The number of real events of every prefix.
            masks: The dropout masks.

        Returns:
            variational_lstm.LSTMState: The top encoder layer's state after the last real event.
        """
        positions = torch.arange(prefixes.size(dim=1), device=prefixes.device)
        active = positions.unsqueeze(dim=0) < lengths.unsqueeze(dim=1)  # [B, P]
        zeros = prefixes.new_zeros(size=(prefixes.size(dim=0), self.width))
        _, states = self.encoder.forward_from_state(
            inputs=prefixes,
            state=variational_lstm.LSTMState(hidden=zeros, cell=zeros),
            masks=masks.encoder,
            active=active,
        )
        return states[-1]

    def decode(
        self,
        inputs: Float[torch.Tensor, 'B T D'],
        encoded: variational_lstm.LSTMState,
        *,
        masks: dropout_masks.DropoutMasks,
    ) -> Float[torch.Tensor, 'B T D']:
        """Run every decoder step, each reading a known input: the first from the summary, the
        rest from every layer's own state, as `start` and `step` do.

        Args:
            inputs: The embedded input of every step.
            encoded: The encoder's summary.
            masks: The dropout masks.

        Returns:
            torch.Tensor: The top decoder layer's output at every step.
        """
        first, states = self.decoder.forward_from_state(
            inputs=inputs[:, :1], state=encoded, masks=masks.decoder
        )
        if inputs.size(dim=1) == 1:
            return first
        rest, _ = self.decoder(inputs=inputs[:, 1:], states=states, masks=masks.decoder)
        return torch.cat([first, rest], dim=1)

    def start(
        self, encoded: variational_lstm.LSTMState, *, masks: dropout_masks.DropoutMasks
    ) -> DecoderState:
        """The decoder state before the first step: the summary, and no layer state yet.

        Args:
            encoded: The encoder's summary.
            masks: Unused: the LSTM computes nothing before the first step.

        Returns:
            DecoderState: The state.
        """
        return DecoderState(encoded=encoded, layers=None)

    def step(
        self,
        inputs: Float[torch.Tensor, 'B D'],
        state: DecoderState,
        *,
        masks: dropout_masks.DropoutMasks,
    ) -> tuple[Float[torch.Tensor, 'B D'], DecoderState]:
        """Take one decoder step.

        Args:
            inputs: The embedded input of every row.
            state: The decoder state.
            masks: The dropout masks.

        Returns:
            The top decoder layer's output and the next state.
        """
        sequence = inputs.unsqueeze(dim=1)  # [B, D] -> [B, 1, D]
        if state.layers is None:
            outputs, layers = self.decoder.forward_from_state(
                inputs=sequence, state=state.encoded, masks=masks.decoder
            )
        else:
            outputs, layers = self.decoder(
                inputs=sequence, states=state.layers, masks=masks.decoder
            )
        return outputs.squeeze(dim=1), DecoderState(encoded=state.encoded, layers=layers)
