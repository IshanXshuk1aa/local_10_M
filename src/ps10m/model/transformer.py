
from __future__ import annotations

from torch import Tensor, nn

from .attention import CausalSelfAttention
from .feedforward import SwiGLU
from .normalization import RMSNorm


class TransformerBlock(nn.Module):
    """Single pre-normalized Transformer block."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        intermediate_size: int,
        max_position_embeddings: int,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.input_norm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )

        self.attention = CausalSelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            max_position_embeddings=max_position_embeddings,
            dropout=dropout,
        )

        self.post_attention_norm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )

        self.feedforward = SwiGLU(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        x = x + self.attention(
            self.input_norm(x)
        )

        x = x + self.feedforward(
            self.post_attention_norm(x)
        )

        return x


class TransformerStack(nn.Module):
    """Stack of Transformer blocks."""

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        intermediate_size: int,
        max_position_embeddings: int,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    intermediate_size=intermediate_size,
                    max_position_embeddings=max_position_embeddings,
                    rms_norm_eps=rms_norm_eps,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(x)

        return x

