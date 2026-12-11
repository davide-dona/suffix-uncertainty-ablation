from collections.abc import Sequence
from typing import NamedTuple, Self

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int64
from torch.nn.utils import rnn

from suffix_uncertainty.data import prefix_suffix
from suffix_uncertainty.data.encoding import events as events_lib


class Prefixes(NamedTuple):
    """A batch of prefixes, each padded with zeros to the length of the longest.

    Attributes:
        events: `[B, P]` the events of every prefix.
        lengths: The number of real events in every prefix.
    """

    events: events_lib.Events
    lengths: Int64[torch.Tensor, ' B']

    @classmethod
    def pad(cls, prefixes: Sequence[events_lib.Events]) -> Self:
        """Pad prefixes to the length of the longest of them.

        Args:
            prefixes: `[P]` the events of every prefix.

        Returns:
            Prefixes: The padded prefixes and their lengths.
        """
        return cls(
            events=events_lib.Events(
                *(
                    rnn.pad_sequence(sequences=list(fields), batch_first=True)
                    for fields in zip(*prefixes, strict=True)
                )
            ),
            lengths=torch.tensor([len(prefix.tokens) for prefix in prefixes], dtype=torch.int64),
        )

    def to(self, device: torch.device) -> 'Prefixes':
        """Move the prefixes to a device.

        Args:
            device: The device moved to.

        Returns:
            Prefixes: The same prefixes, on `device`.
        """
        return Prefixes(events=self.events.to(device), lengths=self.lengths.to(device))

    def repeat_interleave(self, num_copies: int) -> 'Prefixes':
        """Copy every prefix `num_copies` times, the copies of a prefix next to each other, so
        that each copy can be continued independently.

        Args:
            num_copies: The number of copies of every prefix.

        Returns:
            Prefixes: `[B * num_copies, P]`, prefix after prefix.
        """
        return Prefixes(
            events=events_lib.Events(
                *(field.repeat_interleave(num_copies, dim=0) for field in self.events)
            ),
            lengths=self.lengths.repeat_interleave(num_copies, dim=0),
        )

    def last_events(self) -> tuple[Int64[torch.Tensor, ' B'], Float[torch.Tensor, ' B']]:
        """The activity token and the encoded time of every prefix's last event, the event its
        suffix continues from.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The tokens and the times.
        """
        index = (self.lengths - 1).unsqueeze(dim=1)  # [B] -> [B, 1]
        return (
            self.events.tokens.gather(dim=1, index=index).squeeze(dim=1),
            self.events.times.gather(dim=1, index=index).squeeze(dim=1),
        )


class Targets(NamedTuple):
    """What the decoder learns to predict at every position.

    Attributes:
        tokens: The activity tokens: the suffix, then EOS, then PAD, which no loss scores.
        times: The encoded time before every suffix event, 0 elsewhere.
        timed: True at the positions of real suffix events, the only ones with a time target.
    """

    tokens: Int64[torch.Tensor, 'B T']
    times: Float[torch.Tensor, 'B T']
    timed: Bool[torch.Tensor, 'B T']


class PrefixSuffixBatch(NamedTuple):
    """A batch of prefixes and the observed suffix following each.

    Attributes:
        prefixes: The prefixes.
        suffix_tokens: The activity tokens of every suffix, PAD past its end.
        suffix_times: The encoded times of every suffix, 0 past its end.
        suffix_lengths: The number of events of every suffix.
    """

    prefixes: Prefixes
    suffix_tokens: Int64[torch.Tensor, 'B S']
    suffix_times: Float[torch.Tensor, 'B S']
    suffix_lengths: Int64[torch.Tensor, ' B']

    @classmethod
    def collate(cls, items: Sequence[prefix_suffix.PrefixSuffix]) -> Self:
        """Pad items into a batch, as the `collate_fn` of a `DataLoader`.

        Args:
            items: The prefixes and suffixes of the batch.

        Returns:
            PrefixSuffixBatch: The prefixes padded to the longest prefix, the suffixes to the
            longest suffix.
        """
        return cls(
            prefixes=Prefixes.pad([item.prefix for item in items]),
            suffix_tokens=rnn.pad_sequence(
                sequences=[item.suffix_tokens for item in items],
                batch_first=True,
                padding_value=events_lib.SpecialToken.PAD,
            ),
            suffix_times=rnn.pad_sequence(
                sequences=[item.suffix_times for item in items], batch_first=True
            ),
            suffix_lengths=torch.tensor(
                [len(item.suffix_tokens) for item in items], dtype=torch.int64
            ),
        )

    def to(self, device: torch.device) -> 'PrefixSuffixBatch':
        """Move the batch to a device.

        Args:
            device: The device moved to.

        Returns:
            PrefixSuffixBatch: The same batch, on `device`.
        """
        return PrefixSuffixBatch(
            prefixes=self.prefixes.to(device),
            suffix_tokens=self.suffix_tokens.to(device),
            suffix_times=self.suffix_times.to(device),
            suffix_lengths=self.suffix_lengths.to(device),
        )

    def targets(self, length: int | None) -> Targets:
        """The targets of every prefix: its suffix followed by EOS.

        Args:
            length: The number of positions kept, `T`. A suffix shorter than `length` continues
                with EOS, so the model also learns when the case ends. None keeps every suffix
                whole, with one EOS, `T` being the longest suffix plus one.

        Returns:
            Targets: The targets.
        """
        pad = events_lib.SpecialToken.PAD
        tokens = F.pad(self.suffix_tokens, pad=(0, 1), value=pad)  # [B, S] -> [B, S + 1]
        tokens = tokens.scatter(
            dim=1, index=self.suffix_lengths.unsqueeze(dim=1), value=events_lib.SpecialToken.EOS
        )
        times = F.pad(self.suffix_times, pad=(0, 1))
        if length is not None:
            # A negative pad crops: [B, S + 1] -> [B, length]
            tokens = F.pad(tokens, pad=(0, length - tokens.size(dim=1)), value=pad)
            tokens = tokens.masked_fill(tokens == pad, events_lib.SpecialToken.EOS)
            times = F.pad(times, pad=(0, length - times.size(dim=1)))
        positions = torch.arange(tokens.size(dim=1), device=tokens.device)
        timed = positions.unsqueeze(dim=0) < self.suffix_lengths.unsqueeze(dim=1)  # [B, T]
        return Targets(tokens=tokens, times=times, timed=timed)
