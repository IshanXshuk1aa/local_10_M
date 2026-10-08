from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, isfinite


@dataclass
class TrainingMetrics:
    """Accumulates training metrics."""

    total_loss: float = 0.0
    total_tokens: int = 0
    total_steps: int = 0
    total_examples: int = 0

    _loss_values: list[float] = field(
        default_factory=list,
        repr=False,
    )

    def update(
        self,
        loss: float,
        tokens: int,
        examples: int = 0,
    ) -> None:
        loss = float(loss)
        tokens = int(tokens)
        examples = int(examples)

        if not isfinite(loss):
            raise ValueError("loss must be finite")

        if tokens <= 0:
            raise ValueError("tokens must be positive")

        if examples < 0:
            raise ValueError(
                "examples cannot be negative"
            )

        self.total_loss += loss * tokens
        self.total_tokens += tokens
        self.total_steps += 1
        self.total_examples += examples

        self._loss_values.append(loss)

    @property
    def mean_loss(self) -> float:
        if self.total_tokens == 0:
            return 0.0

        return self.total_loss / self.total_tokens

    @property
    def perplexity(self) -> float:
        if self.total_tokens == 0:
            return 1.0

        loss = self.mean_loss

        if loss > 20.0:
            return float("inf")

        return exp(loss)

    def reset(self) -> None:
        self.total_loss = 0.0
        self.total_tokens = 0
        self.total_steps = 0
        self.total_examples = 0
        self._loss_values.clear()

    def state_dict(self) -> dict[str, object]:
        return {
            "total_loss": self.total_loss,
            "total_tokens": self.total_tokens,
            "total_steps": self.total_steps,
            "total_examples": self.total_examples,
            "loss_values": list(self._loss_values),
        }

    def load_state_dict(
        self,
        state: dict[str, object],
    ) -> None:
        self.total_loss = float(
            state["total_loss"]
        )
        self.total_tokens = int(
            state["total_tokens"]
        )
        self.total_steps = int(
            state["total_steps"]
        )
        self.total_examples = int(
            state["total_examples"]
        )

        values = state.get(
            "loss_values",
            [],
        )

        self._loss_values = [
            float(value)
            for value in values
        ]
