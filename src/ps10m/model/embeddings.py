
from __future__ import annotations

import torch
from torch import Tensor, nn


class TokenEmbedding(nn.Module):
    """Token embedding table."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError(
                "vocab_size must be positive."
            )

        if hidden_size <= 0:
            raise ValueError(
                "hidden_size must be positive."
            )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.dtype != torch.long:
            raise TypeError(
                "input_ids must have dtype torch.long."
            )

        if input_ids.numel() > 0:
            if input_ids.min() < 0:
                raise ValueError(
                    "input_ids contains a negative token ID."
                )

            if input_ids.max() >= self.vocab_size:
                raise ValueError(
                    "input_ids contains a token ID "
                    "outside the vocabulary."
                )

        return self.embedding(input_ids)

    @property
    def weight(self) -> nn.Parameter:
        """Return embedding weights for weight tying."""

        return self.embedding.weight
