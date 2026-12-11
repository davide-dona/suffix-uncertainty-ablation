import dataclasses
import enum
import functools
import json
import math
import pathlib
from collections.abc import Sequence
from typing import Any, NamedTuple, Self

import numpy as np
import pseval
import torch
from jaxtyping import Float, Int64

from suffix_uncertainty.data import features

# The value a missing categorical entry is read as, so that a gap is a value of its own.
MISSING = '<MISSING>'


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


@dataclasses.dataclass(frozen=True)
class Codec:
    """Encodes the events of a task as model inputs and decodes generated events, fitted on the
    train split.

    Activity tokens are the `SpecialToken`s, then the task vocabulary in order, whose last entry
    `UNK` stands for any activity the train split does not hold.

    Attributes:
        activities: The task vocabulary.
        resources: The resource channel.
        categorical_attributes: The categorical attributes the encoder reads.
        numeric_attributes: The numeric attributes the encoder reads, the derived features last.
        inter_event_time: The minutes before every event, log-scaled: the decoder's time.
    """

    activities: tuple[str, ...]
    resources: CategoricalColumn
    categorical_attributes: tuple[CategoricalColumn, ...]
    numeric_attributes: tuple[NumericColumn, ...]
    inter_event_time: NumericColumn

    @classmethod
    def fit(
        cls,
        task: pseval.Task,
        *,
        categorical_attributes: Sequence[str],
        numeric_attributes: Sequence[str],
        log_scaled_attributes: Sequence[str],
    ) -> Self:
        """Fit every channel on the task's train split.

        Args:
            task: The task.
            categorical_attributes: The case or event attributes read as categories.
            numeric_attributes: The case or event attributes read as numbers.
            log_scaled_attributes: The numeric attributes that go through log1p.

        Returns:
            Codec: The codec.
        """
        cases = task.train.cases
        derived = [features.derive(case) for case in cases]

        def train_column(name: str) -> np.ndarray:
            return np.concatenate(
                [
                    _column(case=case, name=name, derived=row)
                    for case, row in zip(cases, derived, strict=True)
                ]
            )

        log_scaled = {*log_scaled_attributes, *features.LOG_SCALED}
        return cls(
            activities=task.vocabulary.names,
            resources=CategoricalColumn.fit(
                name='resource', column=np.concatenate([case.resources for case in cases])
            ),
            categorical_attributes=tuple(
                CategoricalColumn.fit(name=name, column=train_column(name))
                for name in categorical_attributes
            ),
            numeric_attributes=tuple(
                NumericColumn.fit(
                    name=name, column=train_column(name), log_scaled=name in log_scaled
                )
                for name in (*numeric_attributes, *features.NAMES)
            ),
            # A case's first event has no previous event, and no suffix starts there.
            inter_event_time=NumericColumn.fit(
                name='inter_event_minutes',
                column=np.concatenate([case.inter_event_minutes[1:] for case in cases]),
                log_scaled=True,
            ),
        )

    @property
    def vocabulary_size(self) -> int:
        """The number of activity tokens, special tokens included."""
        return len(SpecialToken) + len(self.activities)

    def prefix_embedding_sizes(self) -> dict[str, Any]:
        """The table sizes of the prefix embedding.

        Returns:
            dict[str, Any]: The keyword arguments of `PrefixEmbedding` that the codec decides.
        """
        return {
            'vocabulary_size': self.vocabulary_size,
            'resource_vocabulary_size': self.resources.size,
            'categorical_vocabulary_sizes': [column.size for column in self.categorical_attributes],
            'num_numeric_attributes': len(self.numeric_attributes),
        }

    @functools.cached_property
    def _vocabulary(self) -> pseval.Vocabulary:
        return pseval.Vocabulary(names=self.activities)

    def encode(self, case: pseval.Case) -> Events:
        """Encode every event of a case.

        Args:
            case: The case, or a prefix of it.

        Returns:
            Events: `[L]` per channel.
        """
        derived = features.derive(case)
        numeric, present = zip(
            *(
                column.standardize(_column(case=case, name=column.name, derived=derived))
                for column in self.numeric_attributes
            ),
            strict=True,
        )
        categorical = [
            column.encode(_column(case=case, name=column.name, derived=derived))
            for column in self.categorical_attributes
        ]
        times, _ = self.inter_event_time.standardize(case.inter_event_minutes)
        return Events(
            tokens=torch.from_numpy(self._vocabulary.encode(case.activities) + len(SpecialToken)),
            resources=torch.from_numpy(self.resources.encode(case.resources)),
            times=torch.from_numpy(times),
            # [C] x [L] -> [L, C]
            categorical=torch.from_numpy(np.stack(categorical, axis=1))
            if categorical
            else torch.zeros(len(case), 0, dtype=torch.int64),
            numeric=torch.from_numpy(np.stack(numeric, axis=1)),  # [N] x [L] -> [L, N]
            present=torch.from_numpy(np.stack(present, axis=1)),
        )

    def activity_names(self, tokens: np.ndarray) -> np.ndarray:
        """Map generated activity tokens to activity names.

        Args:
            tokens: `[...]` activity tokens. A special token maps to an arbitrary name, so
                callers keep only the tokens before EOS.

        Returns:
            np.ndarray: `[...]` the activity names, as objects.
        """
        names = np.array(self.activities, dtype=object)
        return names[np.maximum(tokens - len(SpecialToken), 0)]

    def inter_event_minutes(self, times: np.ndarray) -> np.ndarray:
        """Map generated times to minutes.

        Args:
            times: `[...]` standardised log1p inter-event minutes.

        Returns:
            np.ndarray: `[...]` float64 non-negative inter-event minutes.
        """
        return self.inter_event_time.restore(times)

    def save(self, path: pathlib.Path) -> None:
        """Write the codec as JSON.

        Args:
            path: The JSON file written.
        """
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2) + '\n')

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a codec written by `save`.

        Args:
            path: The JSON file read.

        Returns:
            Codec: The codec.
        """
        payload = json.loads(path.read_text())

        def categorical(column: dict[str, Any]) -> CategoricalColumn:
            return CategoricalColumn(name=column['name'], values=tuple(column['values']))

        return cls(
            activities=tuple(payload['activities']),
            resources=categorical(payload['resources']),
            categorical_attributes=tuple(map(categorical, payload['categorical_attributes'])),
            numeric_attributes=tuple(
                NumericColumn(**column) for column in payload['numeric_attributes']
            ),
            inter_event_time=NumericColumn(**payload['inter_event_time']),
        )


def _column(case: pseval.Case, name: str, *, derived: dict[str, np.ndarray]) -> np.ndarray:
    """The value of an attribute at every event of a case.

    Args:
        case: The case.
        name: An event attribute, a case attribute, which every event repeats, or a derived
            feature.
        derived: The derived features of the case.

    Returns:
        np.ndarray: `[L]` the values.

    Raises:
        KeyError: If the case has no attribute named `name`.
    """
    if name in case.event_attributes:
        return case.event_attributes[name]
    if name in case.attributes:
        return np.full(len(case), case.attributes[name], dtype=object)
    if name in derived:
        return derived[name]
    raise KeyError(f'Case {case.case_id} has no attribute {name!r}')


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _text(column: np.ndarray) -> list[str]:
    """Categorical values as text, a missing one as `MISSING`."""
    return [MISSING if _is_missing(value) else str(value) for value in column.tolist()]


def _numbers(column: np.ndarray) -> np.ndarray:
    """Numeric values as float64, NaN where missing."""
    if column.dtype != object:
        return column.astype(np.float64)
    return np.array([np.nan if _is_missing(value) else value for value in column], np.float64)
