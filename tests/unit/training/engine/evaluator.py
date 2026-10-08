from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from typing import Iterable

import torch
from torch import nn

from ps10m.training.loss import causal_language_model_loss


@dataclass(frozen=True)
class EvaluationResult:
    """Result produced by model evaluation."""

    loss: float
    perplexity: float
    tokens: int
    batches: int


def _extract_logits(outputs: object) -> torch.Tensor:
    """Extract logits from supported model output formats."""

    if isinstance(outputs, torch.Tensor):
        return outputs

    if hasattr(outputs, "logits"):
        logits = outputs.logits

        if isinstance(logits, torch.Tensor):
            return logits

    if isinstance(outputs, dict):
        logits = outputs.get("logits")

        if isinstance(logits, torch.Tensor):
            return logits

    raise TypeError(
        f"Unsupported model output type: {type(outputs)}"
    )


def _extract_batch(
    batch: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract input IDs and labels from a batch."""

    if isinstance(batch, dict):
        if "input_ids" not in batch:
            raise KeyError(
                "Evaluation batch must contain 'input_ids'"
            )

        input_ids = batch["input_ids"]
        labels = batch.get("labels", input_ids)

    elif isinstance(batch, (tuple, list)):
        if len(batch) == 0:
            raise ValueError(
                "Evaluation batch cannot be empty"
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

    return input_ids, labels


def evaluate(
    model: nn.Module,
    dataloader: Iterable[object],
    device: torch.device | str | None = None,
) -> EvaluationResult:
    """
    Evaluate a causal language model.

    Gradients are disabled during evaluation and the
    model's original training/evaluation mode is restored.
    """

    if device is not None:
        device = torch.device(device)

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    total_batches = 0

    try:
        with torch.no_grad():
            for batch in dataloader:
                input_ids, labels = _extract_batch(batch)

                if device is not None:
                    input_ids = input_ids.to(device)
                    labels = labels.to(device)

                outputs = model(
                    input_ids=input_ids
                )

                logits = _extract_logits(outputs)

                loss = causal_language_model_loss(
                    logits=logits,
                    labels=labels,
                )

                if not torch.isfinite(loss).item():
                    raise FloatingPointError(
                        "Evaluation produced a non-finite loss"
                    )

                tokens = int(labels.numel())

                if tokens <= 0:
                    continue

                total_loss += (
                    float(loss.detach().item())
                    * tokens
                )

                total_tokens += tokens
                total_batches += 1

    finally:
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError(
            "Evaluation dataloader produced no tokens"
        )

    mean_loss = total_loss / total_tokens

    if not isfinite(mean_loss):
        raise FloatingPointError(
            "Evaluation produced a non-finite mean loss"
        )

    perplexity = (
        float("inf")
        if mean_loss > 20.0
        else exp(mean_loss)
    )

    return EvaluationResult(
        loss=mean_loss,
        perplexity=perplexity,
        tokens=total_tokens,
        batches=total_batches,
    )