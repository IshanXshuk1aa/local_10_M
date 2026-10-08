from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.optim import Optimizer

from ps10m.training.engine.evaluator import (
    EvaluationResult,
    evaluate,
)
from ps10m.training.engine.metrics import TrainingMetrics
from ps10m.training.loss import causal_language_model_loss
from ps10m.training.state import TrainingState


@dataclass(frozen=True)
class TrainingStepResult:
    loss: float
    tokens: int


class Trainer:
    """Minimal training engine for PS10M."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        state: TrainingState | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.state = (
            state
            if state is not None
            else TrainingState()
        )

        if device is None:
            try:
                self.device = next(
                    model.parameters()
                ).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)

        self.metrics = TrainingMetrics()

    def _extract_batch(
        self,
        batch: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, dict):
            if "input_ids" not in batch:
                raise KeyError(
                    "Training batch must contain 'input_ids'"
                )

            input_ids = batch["input_ids"]
            labels = batch.get(
                "labels",
                input_ids,
            )

        elif isinstance(batch, (tuple, list)):
            if not batch:
                raise ValueError(
                    "Training batch cannot be empty"
                )

            input_ids = batch[0]
            labels = (
                batch[1]
                if len(batch) > 1
                else input_ids
            )

        else:
            raise TypeError(
                f"Unsupported batch type: {type(batch)}"
            )

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError(
                "input_ids must be a torch.Tensor"
            )

        if not isinstance(labels, torch.Tensor):
            raise TypeError(
                "labels must be a torch.Tensor"
            )

        return (
            input_ids.to(self.device),
            labels.to(self.device),
        )

    def train_step(
        self,
        batch: object,
    ) -> TrainingStepResult:
        """Perform one optimizer step."""

        self.model.train()

        input_ids, labels = self._extract_batch(batch)

        self.optimizer.zero_grad(
            set_to_none=True
        )

        outputs = self.model(
            input_ids=input_ids
        )

        if isinstance(outputs, torch.Tensor):
            logits = outputs

        elif hasattr(outputs, "logits"):
            logits = outputs.logits

        elif isinstance(outputs, dict):
            logits = outputs["logits"]

        else:
            raise TypeError(
                f"Unsupported model output type: {type(outputs)}"
            )

        loss = causal_language_model_loss(
            logits=logits,
            labels=labels,
        )

        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                "Training produced a non-finite loss"
            )

        loss.backward()

        self.optimizer.step()

        tokens = int(labels.numel())

        self.state.advance(
            tokens=tokens
        )

        loss_value = float(
            loss.detach().item()
        )

        return TrainingStepResult(
            loss=loss_value,
            tokens=tokens,
        )

    def train_epoch(
        self,
        dataloader: Iterable[object],
    ) -> float:
        """Train over one complete dataloader."""

        total_loss = 0.0
        total_tokens = 0

        for batch in dataloader:
            result = self.train_step(batch)

            total_loss += (
                result.loss * result.tokens
            )
            total_tokens += result.tokens

        if total_tokens == 0:
            raise ValueError(
                "Training dataloader produced no tokens"
            )

        return total_loss / total_tokens

    def evaluate(
        self,
        dataloader: Iterable[object],
    ) -> EvaluationResult:
        """Evaluate the current model."""

        return evaluate(
            model=self.model,
            dataloader=dataloader,
            device=self.device,
        )