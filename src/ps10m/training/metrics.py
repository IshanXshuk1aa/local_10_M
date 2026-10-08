from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class TrainingMetrics:
    """Accumulated training metrics."""

    loss_sum: float = 0.0
    steps: int = 0
    tokens: int = 0

    def update(
        self,
        loss: float,
        tokens: int = 0,
    ) -> None:
        if not math.isfinite(loss):
            raise ValueError(
                "loss must be finite"
            )

        if tokens < 0:
            raise ValueError(
                "tokens cannot be negative"
            )

        self.loss_sum += loss
        self.steps += 1
        self.tokens += tokens

    @property
    def mean_loss(self) -> float:
        if self.steps == 0:
            return 0.0

        return self.loss_sum / self.steps

    @property
    def perplexity(self) -> float:
        loss = self.mean_loss

        if loss <= 0:
            return 1.0

        if loss > 20:
            return float("inf")

        return math.exp(loss)

    def reset(self) -> None:
        self.loss_sum = 0.0
        self.steps = 0
        self.tokens = 0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "loss": self.mean_loss,
            "perplexity": self.perplexity,
            "steps": self.steps,
            "tokens": self.tokens,
        }

