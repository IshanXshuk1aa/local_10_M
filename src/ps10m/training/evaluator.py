from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn

from .loss import causal_language_model_loss


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    batches: Iterable[dict[str, Tensor]],
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    """
    Evaluate a causal language model.

    Returns:
        loss
        perplexity
        batches
        tokens
    """

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_batches = 0
    total_tokens = 0

    try:
        for batch in batches:
            if max_batches is not None and total_batches >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            attention_mask = batch.get("attention_mask")

            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            if isinstance(outputs, Tensor):
                logits = outputs
            elif hasattr(outputs, "logits"):
                logits = outputs.logits
            elif isinstance(outputs, dict) and "logits" in outputs:
                logits = outputs["logits"]
            else:
                raise TypeError(
                    "model output must be a Tensor, "
                    "object with .logits, or dict containing 'logits'"
                )

            loss = causal_language_model_loss(
                logits=logits,
                labels=labels,
            )

            valid_tokens = int(
                (labels[:, 1:] != -100).sum().item()
            )

            total_loss += float(loss.item())
            total_batches += 1
            total_tokens += valid_tokens

    finally:
        if was_training:
            model.train()

    if total_batches == 0:
        return {
            "loss": 0.0,
            "perplexity": 1.0,
            "batches": 0.0,
            "tokens": 0.0,
        }

    mean_loss = total_loss / total_batches

    perplexity = (
        float(torch.exp(torch.tensor(mean_loss)))
        if mean_loss < 20
        else float("inf")
    )

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "batches": float(total_batches),
        "tokens": float(total_tokens),
    }

