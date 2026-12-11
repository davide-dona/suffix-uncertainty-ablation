from typing import Protocol, Self

import torch
from jaxtyping import Float, Int64

from suffix_uncertainty.models import dropout


class Rows(Protocol):
    """Values that hold one entry per row of a batch, such as dropout masks or a decoder state."""

    def select(self, rows: Int64[torch.Tensor, ' R']) -> Self:
        """Keep only some rows, such as the ones still decoding.

        Args:
            rows: The indices of the rows kept, in the order kept.

        Returns:
            Self: The entries of the rows kept.
        """
        ...


class Backbone[MasksT: Rows, EncodedT, StateT: Rows](Protocol):
    """An encoder of prefixes and a decoder of suffixes over embedded events.

    Every call receives the dropout masks of its rows as a value, so no module stores masks, and
    the decoder starts from the last prefix event.
    """

    def sample_masks(
        self, rows: int, *, sampling: dropout.Sampling, generator: torch.Generator | None
    ) -> MasksT:
        """Sample one set of dropout masks per row, every site included.

        Args:
            rows: The number of rows.
            sampling: `mc_dropout` samples the masks, `deterministic` gives masks of ones.
            generator: The source of randomness, the global one when None.

        Returns:
            MasksT: The masks.
        """
        ...

    def encode(
        self,
        prefixes: Float[torch.Tensor, 'B P D'],
        lengths: Int64[torch.Tensor, ' B'],
        *,
        masks: MasksT,
    ) -> EncodedT:
        """Read the embedded prefix events.

        Args:
            prefixes: The embedded events, padding past each length.
            lengths: The number of real events of every prefix.
            masks: The dropout masks.

        Returns:
            EncodedT: What the decoder reads of the prefixes.
        """
        ...

    def decode(
        self, inputs: Float[torch.Tensor, 'B T D'], encoded: EncodedT, *, masks: MasksT
    ) -> Float[torch.Tensor, 'B T D']:
        """Run every decoder step at once, each reading a known input (teacher forcing).

        Args:
            inputs: The embedded input of every step.
            encoded: The encoded prefixes.
            masks: The dropout masks.

        Returns:
            torch.Tensor: The features of every step, the same as `start` and `step` give.
        """
        ...

    def start(self, encoded: EncodedT, *, masks: MasksT) -> StateT:
        """The decoder state before the first step.

        Args:
            encoded: The encoded prefixes.
            masks: The dropout masks.

        Returns:
            StateT: The state.
        """
        ...

    def step(
        self, inputs: Float[torch.Tensor, 'B D'], state: StateT, *, masks: MasksT
    ) -> tuple[Float[torch.Tensor, 'B D'], StateT]:
        """Take one decoder step.

        Args:
            inputs: The embedded input of every row.
            state: The decoder state.
            masks: The dropout masks.

        Returns:
            The features of the step and the next state.
        """
        ...
