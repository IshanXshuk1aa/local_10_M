
from __future__ import annotations

from torch import Tensor, nn


class LMHead(nn.Module):
    """
    Language-model output projection.

    Supports tied weights with the token embedding matrix.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        embedding_weight: nn.Parameter | None = None,
    ) -> None:
        super().__init__()

        if embedding_weight is not None:
            if embedding_weight.shape != (
                vocab_size,
                hidden_size,
            ):
                raise ValueError(
                    "Embedding weight shape does not match "
                    "vocabulary and hidden dimensions."
                )

            self.weight = embedding_weight
            self.bias = None

        else:
            self.weight = nn.Parameter(
                __import__("torch").empty(
                    vocab_size,
                    hidden_size,
                )
            )

            nn.init.normal_(
                self.weight,
                mean=0.0,
                std=0.02,
            )

            self.bias = None

    def forward(
        self,
        hidden_states: Tensor,
    ) -> Tensor:
        return hidden_states @ self.weight.t()

