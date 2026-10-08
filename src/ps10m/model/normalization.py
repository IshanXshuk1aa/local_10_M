from __future__ import annotations

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Normalizes each token independently across the hidden dimension.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if eps <= 0:
            raise ValueError("eps must be positive.")

        self.hidden_size = hidden_size
        self.eps = eps

        self.weight = nn.Parameter(
            torch.ones(hidden_size)
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.size(-1) != self.hidden_size:
            raise ValueError(
                f"Expected last dimension {self.hidden_size}, "
                f"got {x.size(-1)}."
            )

        variance = x.pow(2).mean(
            dim=-1,
            keepdim=True,
        )

        x = x * torch.rsqrt(
            variance + self.eps
        )

        return self.weight * x

