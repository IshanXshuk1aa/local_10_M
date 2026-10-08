from __future__ import annotations

import torch


def get_memory_stats() -> dict[str, int]:
    """
    Return CUDA memory statistics.

    On CPU-only systems, values are zero.
    """

    if not torch.cuda.is_available():
        return {
            "allocated": 0,
            "reserved": 0,
            "peak_allocated": 0,
        }

    return {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak_allocated": (
            torch.cuda.max_memory_allocated()
        ),
    }


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

