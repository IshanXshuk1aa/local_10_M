
from __future__ import annotations

import torch
from torch import Tensor, nn


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Precomputes cosine and sine frequencies and applies them
    to query/key representations.
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,
        base: float = 10000.0,
    ) -> None:
        super().__init__()

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be a positive even number."
            )

        if max_position_embeddings <= 0:
            raise ValueError(
                "max_position_embeddings must be positive."
            )

        self.head_dim = head_dim
        self.max_position_embeddings = (
            max_position_embeddings
        )
        self.base = base

        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(
                    0,
                    head_dim,
                    2,
                    dtype=torch.float32,
                )
                / head_dim
            )
        )

        positions = torch.arange(
            max_position_embeddings,
            dtype=torch.float32,
        )

        frequencies = torch.outer(
            positions,
            inv_freq,
        )

        self.register_buffer(
            "cos_cached",
            frequencies.cos()[None, None, :, :],
            persistent=False,
        )

        self.register_buffer(
            "sin_cached",
            frequencies.sin()[None, None, :, :],
            persistent=False,
        )

    def forward(
        self,
        x: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Return cosine and sine tensors.

        Input shape:
            [batch, heads, sequence, head_dim]
        """

        sequence_length = x.size(-2)

        if sequence_length > self.max_position_embeddings:
            raise ValueError(
                "Sequence length exceeds configured "
                "maximum position embeddings."
            )

        cos = self.cos_cached[
            :, :, :sequence_length, :
        ]

        sin = self.sin_cached[
            :, :, :sequence_length, :
        ]

        return cos, sin


def rotate_half(x: Tensor) -> Tensor:
    """Rotate the last dimension by 90 degrees."""

    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    return torch.stack(
        (-x2, x1),
        dim=-1,
    ).flatten(-2)


def apply_rotary_embedding(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply RoPE to query and key tensors."""

    cos = torch.repeat_interleave(
        cos,
        2,
        dim=-1,
    )

    sin = torch.repeat_interleave(
        sin,
        2,
        dim=-1,
    )

    q_rotated = (
        q * cos
        + rotate_half(q) * sin
    )

    k_rotated = (
        k * cos
        + rotate_half(k) * sin
    )

    return q_rotated, k_rotated

