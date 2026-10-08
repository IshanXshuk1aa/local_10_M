from __future__ import annotations

import time


class ThroughputMeter:
    """Measure training tokens per second."""

    def __init__(self) -> None:
        self.start_time = time.perf_counter()
        self.tokens = 0

    def update(self, tokens: int) -> None:
        if tokens < 0:
            raise ValueError(
                "tokens cannot be negative"
            )

        self.tokens += tokens

    @property
    def elapsed_seconds(self) -> float:
        return max(
            time.perf_counter() - self.start_time,
            1e-9,
        )

    @property
    def tokens_per_second(self) -> float:
        return (
            self.tokens
            / self.elapsed_seconds
        )

    def reset(self) -> None:
        self.start_time = time.perf_counter()
        self.tokens = 0

