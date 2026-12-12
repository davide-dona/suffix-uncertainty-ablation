import dataclasses
import functools
from typing import Self

import numpy as np

from suffix_uncertainty.data.encoding import missing

# The value a missing categorical entry is read as, so that a gap is a value of its own.
MISSING = '<MISSING>'


@dataclasses.dataclass(frozen=True)
class CategoricalColumn:
    """A categorical channel and its train values. Row 0 is padding and row 1 stands for any
    value the train split does not hold; the train values follow, sorted.

    Attributes:
        name: The attribute read.
        values: The train values as text, a missing one as `MISSING`.
    """

    name: str
    values: tuple[str, ...]

    @classmethod
    def fit(cls, name: str, column: np.ndarray) -> Self:
        """Collect the values of a channel on the train split.

        Args:
            name: The attribute read.
            column: `[E]` its value at every train event.

        Returns:
            CategoricalColumn: The channel.
        """
        return cls(name=name, values=tuple(sorted(set(_text(column)))))

    @property
    def size(self) -> int:
        """The number of rows of the channel's embedding table."""
        return len(self.values) + 2

    @functools.cached_property
    def _rows(self) -> dict[str, int]:
        return {value: row for row, value in enumerate(self.values, start=2)}

    def encode(self, column: np.ndarray) -> np.ndarray:
        """Map values to their rows, 1 for a value the train split does not hold.

        Args:
            column: `[L]` the values.

        Returns:
            np.ndarray: `[L]` int64 the row of every value.
        """
        return np.fromiter((self._rows.get(value, 1) for value in _text(column)), np.int64)


def _text(column: np.ndarray) -> list[str]:
    """Categorical values as text, a missing one as `MISSING`."""
    return [MISSING if missing.is_missing(value) else str(value) for value in column.tolist()]
