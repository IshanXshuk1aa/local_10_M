from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DataRecord:
    """
    Canonical representation of one PS-10M training example.

    text:
        Final text presented to the tokenizer.

    source:
        Dataset/source identifier.

    task:
        Optional task category such as math, code, reasoning,
        or tool-use.

    metadata:
        Optional additional information.
    """

    text: str
    source: str = "unknown"
    task: str = "general"
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")

        if not self.text.strip():
            raise ValueError("text cannot be empty")

        if not isinstance(self.source, str):
            raise TypeError("source must be a string")

        if not isinstance(self.task, str):
            raise TypeError("task must be a string")


@dataclass(frozen=True)
class DatasetStats:
    """Statistics produced during dataset validation."""

    total_records: int
    valid_records: int
    invalid_records: int
    empty_records: int
    duplicate_records: int
    min_length: int
    max_length: int
    mean_length: float

    @property
    def validity_ratio(self) -> float:
        if self.total_records == 0:
            return 0.0

        return self.valid_records / self.total_records
