from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingState:
    """Mutable state required to resume training."""

    step: int = 0
    epoch: int = 0
    tokens_seen: int = 0
    best_eval_loss: float | None = None

    def advance(
        self,
        tokens: int = 0,
    ) -> None:
        if tokens < 0:
            raise ValueError(
                "tokens cannot be negative"
            )

        self.step += 1
        self.tokens_seen += tokens

    def update_best(
        self,
        eval_loss: float,
    ) -> bool:
        if self.best_eval_loss is None:
            self.best_eval_loss = eval_loss
            return True

        if eval_loss < self.best_eval_loss:
            self.best_eval_loss = eval_loss
            return True

        return False

