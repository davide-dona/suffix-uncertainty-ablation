import dataclasses
from typing import Self

import numpy as np

from suffix_uncertainty.data.encoding import missing


@dataclasses.dataclass(frozen=True)
class NumericColumn:
    """A numeric channel and the train statistics it is standardised with.

    Attributes:
        name: The attribute read.
        log_scaled: Whether the values go through log1p before the standardisation.
        mean: The mean of the train values, after the log1p if any.
        std: Their standard deviation, 1 for a channel that never varies.
    """

    name: str
    log_scaled: bool
    mean: float
    std: float

    @classmethod
    def fit(cls, name: str, column: np.ndarray, *, log_scaled: bool) -> Self:
        """Fit the standardisation of a channel on the train split, skipping missing values.

        Args:
            name: The attribute read.
            column: `[E]` its value at every train event.
            log_scaled: Whether the values go through log1p first.

        Returns:
            NumericColumn: The channel.

        Raises:
            ValueError: If the channel holds no value, or a negative one while log-scaled.
        """
        values = _numbers(column)
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError(f'{name!r} holds no value on the train split')
        if log_scaled and values.min() < 0:
            raise ValueError(f'{name!r} is log-scaled but holds a negative value')
        scaled = np.log1p(values) if log_scaled else values
        std = float(scaled.std())
        return cls(name=name, log_scaled=log_scaled, mean=float(scaled.mean()), std=std or 1.0)

    def standardize(self, column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Standardise values against the train statistics.

        Args:
            column: `[L]` the values, NaN or None where missing.

        Returns:
            tuple[np.ndarray, np.ndarray]: `[L]` float32 standardised values, 0 where missing,
            and `[L]` float32 1 where a value is present.
        """
        values = _numbers(column)
        present = np.isfinite(values)
        values = np.where(present, values, 0.0)
        scaled = np.log1p(values) if self.log_scaled else values
        standardized = np.where(present, (scaled - self.mean) / self.std, 0.0)
        return standardized.astype(np.float32), present.astype(np.float32)

    def restore(self, standardized: np.ndarray) -> np.ndarray:
        """Turn standardised values back into the non-negative quantity they stand for.

        Args:
            standardized: `[...]` standardised values.

        Returns:
            np.ndarray: `[...]` float64 values in the original unit, negative ones read as 0.
        """
        scaled = standardized.astype(np.float64) * self.std + self.mean
        return np.maximum(np.expm1(scaled) if self.log_scaled else scaled, 0.0)


def _numbers(column: np.ndarray) -> np.ndarray:
    """Numeric values as float64, NaN where missing."""
    if column.dtype != object:
        return column.astype(np.float64)
    return np.array(
        [np.nan if missing.is_missing(value) else value for value in column], np.float64
    )
