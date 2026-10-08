from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def causal_language_model_loss(
    logits: Tensor,
    labels: Tensor,
    ignore_index: int = -100,
) -> Tensor:
    """
    Calculate next-token prediction loss.

    logits:
        [batch, sequence, vocabulary]

    labels:
        [batch, sequence]
    """

    if logits.ndim != 3:
        raise ValueError(
            "logits must have shape [batch, sequence, vocab]"
        )

    if labels.ndim != 2:
        raise ValueError(
            "labels must have shape [batch, sequence]"
        )

    if logits.shape[:2] != labels.shape:
        raise ValueError(
            "logits and labels have incompatible shapes"
        )

    if logits.shape[1] < 2:
        raise ValueError(
            "sequence length must be at least 2"
        )

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )

