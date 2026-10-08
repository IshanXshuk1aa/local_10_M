from __future__ import annotations

import torch
from torch import nn


def create_optimizer(
    model: nn.Module,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    """Create AdamW with separate decay/no-decay parameter groups."""

    if learning_rate <= 0:
        raise ValueError(
            "learning_rate must be positive"
        )

    if weight_decay < 0:
        raise ValueError(
            "weight_decay cannot be negative"
        )

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if parameter.ndim >= 2:
            decay_params.append(parameter)
        else:
            no_decay_params.append(parameter)

    parameter_groups = [
        {
            "params": decay_params,
            "weight_decay": weight_decay,
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
        },
    ]

    return torch.optim.AdamW(
        parameter_groups,
        lr=learning_rate,
        betas=betas,
        eps=eps,
    )

