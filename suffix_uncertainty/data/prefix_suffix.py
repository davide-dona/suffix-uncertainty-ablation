from typing import NamedTuple

import pseval
import torch
from jaxtyping import Float, Int64
from torch.utils import data as torch_data

from suffix_uncertainty.data.encoding import codec as codec_lib
from suffix_uncertainty.data.encoding import events as events_lib


class PrefixSuffix(NamedTuple):
    """One example: the events of a prefix and the observed suffix following it.

    Attributes:
        prefix: `[P]` the encoded events of the prefix.
        suffix_tokens: The activity token of every suffix event.
        suffix_times: The encoded time before every suffix event.
    """

    prefix: events_lib.Events
    suffix_tokens: Int64[torch.Tensor, ' S']
    suffix_times: Float[torch.Tensor, ' S']


class PrefixSuffixDataset(torch_data.Dataset[PrefixSuffix]):
    """Every scored prefix of a log, paired with the suffix that follows it.

    Each case is encoded once; its prefixes and suffixes are slices of its events, so the dataset
    holds every event once however many prefixes a case has.
    """

    def __init__(self, log: pseval.Log, codec: codec_lib.Codec) -> None:
        """
        Args:
            log: A split of a task.
            codec: Encodes the events.
        """
        self.case_events = [codec.encode(case) for case in log.cases]
        positions = {case.case_id: position for position, case in enumerate(log.cases)}
        # One row per prefix: the position of its case in the log, and its length. The view keeps
        # two columns when there are no prefixes.
        self.index = torch.tensor(
            [(positions[ref.case_id], ref.length) for ref in log.prefix_refs()],
            dtype=torch.int64,
        ).view(-1, 2)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> PrefixSuffix:
        position, length = self.index[i].tolist()
        events = self.case_events[position]
        return PrefixSuffix(
            prefix=events_lib.Events(*(field[:length] for field in events)),
            suffix_tokens=events.tokens[length:],
            suffix_times=events.times[length:],
        )
