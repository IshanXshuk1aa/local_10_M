from __future__ import annotations

import random
from collections.abc import Sequence

from ps10m.data.schema import DataRecord


def split_records(
    records: Sequence[DataRecord],
    validation_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[DataRecord], list[DataRecord]]:
    """
    Deterministically split records into train and validation sets.
    """

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError(
            "validation_ratio must be between 0 and 1"
        )

    if len(records) < 2:
        raise ValueError(
            "at least two records are required"
        )

    indices = list(range(len(records)))

    rng = random.Random(seed)
    rng.shuffle(indices)

    validation_size = max(
        1,
        int(len(records) * validation_ratio),
    )

    validation_indices = set(
        indices[:validation_size]
    )

    train_records = [
        records[index]
        for index in indices
        if index not in validation_indices
    ]

    validation_records = [
        records[index]
        for index in indices
        if index in validation_indices
    ]

    return train_records, validation_records

