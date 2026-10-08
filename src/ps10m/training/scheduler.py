from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def create_cosine_scheduler(
    optimizer: Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """Linear warmup followed by cosine decay."""

    if warmup_steps < 0:
        raise ValueError(
            "warmup_steps cannot be negative"
        )

    if total_steps <= 0:
        raise ValueError(
            "total_steps must be positive"
        )

    if warmup_steps > total_steps:
        raise ValueError(
            "warmup_steps cannot exceed total_steps"
        )

    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(
            "min_lr_ratio must be between 0 and 1"
        )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            if warmup_steps == 0:
                return 1.0

            return float(step + 1) / float(warmup_steps)

        if step >= total_steps:
            return min_lr_ratio

        progress = (
            step - warmup_steps
        ) / max(
            1,
            total_steps - warmup_steps,
        )

        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return min_lr_ratio + (
            1.0 - min_lr_ratio
        ) * cosine

    return LambdaLR(
        optimizer,
        lr_lambda,
    )

