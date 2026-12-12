import dataclasses
import functools
import json
import pathlib
from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import pseval
import torch

from suffix_uncertainty.data.encoding import categorical_column, features, numeric_column
from suffix_uncertainty.data.encoding import events as events_lib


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
    resources: categorical_column.CategoricalColumn
    categorical_attributes: tuple[categorical_column.CategoricalColumn, ...]
    numeric_attributes: tuple[numeric_column.NumericColumn, ...]
    inter_event_time: numeric_column.NumericColumn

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
            resources=categorical_column.CategoricalColumn.fit(
                name='resource', column=np.concatenate([case.resources for case in cases])
            ),
            categorical_attributes=tuple(
                categorical_column.CategoricalColumn.fit(name=name, column=train_column(name))
                for name in categorical_attributes
            ),
            numeric_attributes=tuple(
                numeric_column.NumericColumn.fit(
                    name=name, column=train_column(name), log_scaled=name in log_scaled
                )
                for name in (*numeric_attributes, *features.NAMES)
            ),
            # A case's first event has no previous event, and no suffix starts there.
            inter_event_time=numeric_column.NumericColumn.fit(
                name='inter_event_minutes',
                column=np.concatenate([case.inter_event_minutes[1:] for case in cases]),
                log_scaled=True,
            ),
        )

    @property
    def vocabulary_size(self) -> int:
        """The number of activity tokens, special tokens included."""
        return len(events_lib.SpecialToken) + len(self.activities)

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

    def encode(self, case: pseval.Case) -> events_lib.Events:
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
        return events_lib.Events(
            tokens=torch.from_numpy(
                self._vocabulary.encode(case.activities) + len(events_lib.SpecialToken)
            ),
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
        return names[np.maximum(tokens - len(events_lib.SpecialToken), 0)]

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

        def categorical(column: dict[str, Any]) -> categorical_column.CategoricalColumn:
            return categorical_column.CategoricalColumn(
                name=column['name'], values=tuple(column['values'])
            )

        return cls(
            activities=tuple(payload['activities']),
            resources=categorical(payload['resources']),
            categorical_attributes=tuple(map(categorical, payload['categorical_attributes'])),
            numeric_attributes=tuple(
                numeric_column.NumericColumn(**column) for column in payload['numeric_attributes']
            ),
            inter_event_time=numeric_column.NumericColumn(**payload['inter_event_time']),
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
