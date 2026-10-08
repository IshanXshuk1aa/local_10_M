
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .positional import (
    RotaryEmbedding,
    apply_rotary_embedding,
)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        max_position_embeddings: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by "
                "num_attention_heads."
            )

        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible "
                "by num_key_value_heads."
            )

        self.hidden_size = hidden_size
        self.num_attention_heads = (
            num_attention_heads
        )
        self.num_key_value_heads = (
            num_key_value_heads
        )

        self.head_dim = (
            hidden_size // num_attention_heads
        )

        self.query = nn.Linear(
            hidden_size,
            num_attention_heads * self.head_dim,
            bias=False,
        )

        self.key = nn.Linear(
            hidden_size,
            num_key_value_heads * self.head_dim,
            bias=False,
        )

        self.value = nn.Linear(
            hidden_size,
            num_key_value_heads * self.head_dim,
            bias=False,
        )

        self.output = nn.Linear(
            hidden_size,
            hidden_size,
            bias=False,
        )

        self.rotary = RotaryEmbedding(
            head_dim=self.head_dim,
            max_position_embeddings=max_position_embeddings,
        )

        self.dropout = nn.Dropout(dropout)

    def _split_heads(
        self,
        x: Tensor,
        num_heads: int,
    ) -> Tensor:
        batch_size, sequence_length, _ = x.shape

        x = x.view(
            batch_size,
            sequence_length,
            num_heads,
            self.head_dim,
        )

        return x.transpose(1, 2)

    def _repeat_kv(
        self,
        x: Tensor,
    ) -> Tensor:
        if (
            self.num_attention_heads
            == self.num_key_value_heads
        ):
            return x

        repetitions = (
            self.num_attention_heads
            // self.num_key_value_heads
        )

        return x.repeat_interleave(
            repetitions,
            dim=1,
        )

    def forward(
        self,
        hidden_states: Tensor,
    ) -> Tensor:
        batch_size, sequence_length, _ = (
            hidden_states.shape
        )

        q = self.query(hidden_states)
        k = self.key(hidden_states)
        v = self.value(hidden_states)

        q = self._split_heads(
            q,
            self.num_attention_heads,
        )

        k = self._split_heads(
            k,
            self.num_key_value_heads,
        )

        v = self._split_heads(
            v,
            self.num_key_value_heads,
        )

        cos, sin = self.rotary(q)

        q, k = apply_rotary_embedding(
            q,
            k,
            cos,
            sin,
        )

        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        attention_scores = (
            torch.matmul(
                q,
                k.transpose(-2, -1),
            )
            / math.sqrt(self.head_dim)
        )

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=hidden_states.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        attention_scores = attention_scores.masked_fill(
            causal_mask,
            torch.finfo(
                attention_scores.dtype
            ).min,
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=-1,
        )

        attention_weights = self.dropout(
            attention_weights
        )

        context = torch.matmul(
            attention_weights,
            v,
        )

        context = context.transpose(
            1,
            2,
        ).contiguous()

        context = context.view(
            batch_size,
            sequence_length,
            self.hidden_size,
        )

        return self.output(context)

