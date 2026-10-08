
from __future__ import annotations

from torch import Tensor, nn


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
    ) -> None:
        super().__init__()

        self.gate = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False,
        )

        self.up = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=False,
        )

        self.down = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=False,
        )

        self.activation = nn.SiLU()

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        gated = self.activation(
            self.gate(x)
        )

        return self.down(
            gated * self.up(x)
        )

