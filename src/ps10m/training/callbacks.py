from __future__ import annotations

from typing import Protocol


class TrainingCallback(Protocol):
    """Interface for training callbacks."""

    def on_train_start(self, state: object) -> None:
        ...

    def on_step_end(
        self,
        state: object,
        metrics: dict[str, float | int],
    ) -> None:
        ...

    def on_evaluation(
        self,
        state: object,
        metrics: dict[str, float | int],
    ) -> None:
        ...

    def on_train_end(self, state: object) -> None:
        ...


class LoggingCallback:
    """Simple console logging callback."""

    def __init__(self, log_every: int = 10) -> None:
        if log_every <= 0:
            raise ValueError("log_every must be positive")

        self.log_every = log_every

    def on_train_start(self, state: object) -> None:
        print("Training started.")

    def on_step_end(
        self,
        state: object,
        metrics: dict[str, float | int],
    ) -> None:
        step = getattr(state, "step", 0)

        if step % self.log_every != 0:
            return

        loss = metrics.get("loss", 0.0)
        lr = metrics.get("learning_rate", 0.0)
        tokens = metrics.get("tokens", 0)

        print(
            f"step={step} "
            f"loss={float(loss):.4f} "
            f"lr={float(lr):.6g} "
            f"tokens={int(tokens)}"
        )

    def on_evaluation(
        self,
        state: object,
        metrics: dict[str, float | int],
    ) -> None:
        step = getattr(state, "step", 0)

        loss = metrics.get("loss", 0.0)
        perplexity = metrics.get("perplexity", 0.0)

        print(
            f"eval step={step} "
            f"loss={float(loss):.4f} "
            f"ppl={float(perplexity):.4f}"
        )

    def on_train_end(self, state: object) -> None:
        print("Training finished.")

