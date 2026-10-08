from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ps10m.training.checkpoint import save_checkpoint
from ps10m.training.engine.evaluator import EvaluationResult
from ps10m.training.engine.trainer import Trainer


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int
    eval_interval: int = 0
    checkpoint_interval: int = 0
    checkpoint_dir: str | Path | None = None
    max_epochs: int | None = None

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError(
                "max_steps must be greater than zero"
            )

        if self.eval_interval < 0:
            raise ValueError(
                "eval_interval cannot be negative"
            )

        if self.checkpoint_interval < 0:
            raise ValueError(
                "checkpoint_interval cannot be negative"
            )

        if (
            self.max_epochs is not None
            and self.max_epochs <= 0
        ):
            raise ValueError(
                "max_epochs must be greater than zero"
            )


@dataclass(frozen=True)
class TrainingResult:
    steps: int
    epochs: int
    final_loss: float
    evaluation: EvaluationResult | None
    checkpoint_path: Path | None = None


class TrainingLoop:
    """High-level orchestration for PS10M training."""

    def __init__(
        self,
        trainer: Trainer,
        config: TrainingConfig,
    ) -> None:
        self.trainer = trainer
        self.config = config

        if (
            config.checkpoint_interval > 0
            and config.checkpoint_dir is None
        ):
            raise ValueError(
                "checkpoint_dir is required when "
                "checkpoint_interval is enabled"
            )

    def run(
        self,
        train_dataloader: Iterable[object],
        eval_dataloader: Iterable[object] | None = None,
    ) -> TrainingResult:

        state = self.trainer.state

        final_loss = 0.0
        final_evaluation = None
        checkpoint_path = None

        while state.step < self.config.max_steps:

            if (
                self.config.max_epochs is not None
                and state.epoch >= self.config.max_epochs
            ):
                break

            remaining_steps = (
                self.config.max_steps - state.step
            )

            epoch_loss = self.trainer.train_epoch(
                self._limited_dataloader(
                    train_dataloader,
                    remaining_steps,
                )
            )

            final_loss = epoch_loss
            state.epoch += 1

            if (
                eval_dataloader is not None
                and self.config.eval_interval > 0
                and state.step % self.config.eval_interval == 0
            ):
                final_evaluation = (
                    self.trainer.evaluate(
                        eval_dataloader
                    )
                )

            if (
                self.config.checkpoint_interval > 0
                and state.step % self.config.checkpoint_interval == 0
            ):
                checkpoint_path = self._save_checkpoint()

        return TrainingResult(
            steps=state.step,
            epochs=state.epoch,
            final_loss=final_loss,
            evaluation=final_evaluation,
            checkpoint_path=checkpoint_path,
        )

    def _save_checkpoint(self) -> Path:
        checkpoint_dir = Path(
            self.config.checkpoint_dir
        )

        checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = (
            checkpoint_dir
            / f"checkpoint_step_{self.trainer.state.step}.pt"
        )

        return save_checkpoint(
            path=path,
            model=self.trainer.model,
            optimizer=self.trainer.optimizer,
            scheduler=None,
            state=self.trainer.state,
        )

    @staticmethod
    def _limited_dataloader(
        dataloader: Iterable[object],
        remaining_steps: int,
    ):
        for index, batch in enumerate(dataloader):
            if index >= remaining_steps:
                break

            yield batch