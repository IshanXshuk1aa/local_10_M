from __future__ import annotations

from collections.abc import Iterable

from ps10m.data.schema import DataRecord, DatasetStats


def validate_record(record: DataRecord) -> bool:
    """Return True when a record is structurally valid."""

    try:
        if not isinstance(record, DataRecord):
            return False

        if not record.text.strip():
            return False

        if not record.source.strip():
            return False

        if not record.task.strip():
            return False

        return True

    except (AttributeError, TypeError):
        return False


def calculate_stats(
    records: Iterable[DataRecord],
) -> DatasetStats:
    """Calculate basic dataset quality statistics."""

    records_list = list(records)

    total = len(records_list)
    valid = 0
    invalid = 0
    empty = 0

    lengths: list[int] = []
    seen: set[str] = set()
    duplicates = 0

    for record in records_list:
        if not validate_record(record):
            invalid += 1

            if isinstance(record, DataRecord):
                if not record.text.strip():
                    empty += 1

            continue

        valid += 1

        length = len(record.text)
        lengths.append(length)

        if record.text in seen:
            duplicates += 1
        else:
            seen.add(record.text)

    if lengths:
        minimum = min(lengths)
        maximum = max(lengths)
        mean = sum(lengths) / len(lengths)
    else:
        minimum = 0
        maximum = 0
        mean = 0.0

    return DatasetStats(
        total_records=total,
        valid_records=valid,
        invalid_records=invalid,
        empty_records=empty,
        duplicate_records=duplicates,
        min_length=minimum,
        max_length=maximum,
        mean_length=mean,
    )


def validate_dataset(
    records: Iterable[DataRecord],
) -> DatasetStats:
    """
    Validate the complete dataset and return statistics.

    Raises:
        ValueError if no valid records exist.
    """

    stats = calculate_stats(records)

    if stats.valid_records == 0:
        raise ValueError(
            "dataset contains no valid records"
        )

    return stats

