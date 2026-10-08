from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from .embeddings import TokenEmbedding
from .normalization import RMSNorm
from .output_head import LMHead
from .transformer import TransformerStack


class PS10MModel(nn.Module):
    """PS-10M decoder-only Transformer."""

    def __init__(
        self,
        vocab_size: int = 8192,
        hidden_size: int = 256,
        num_layers: int = 6,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 8,
        intermediate_size: int = 688,
        max_position_embeddings: int = 2048,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
        target_parameters: int = 10_000_000,
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        if num_attention_heads <= 0:
            raise ValueError(
                "num_attention_heads must be positive."
            )

        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by "
                "num_attention_heads."
            )

        if num_key_value_heads <= 0:
            raise ValueError(
                "num_key_value_heads must be positive."
            )

        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by "
                "num_key_value_heads."
            )

        if intermediate_size <= 0:
            raise ValueError(
                "intermediate_size must be positive."
            )

        if max_position_embeddings <= 0:
            raise ValueError(
                "max_position_embeddings must be positive."
            )

        if target_parameters <= 0:
            raise ValueError(
                "target_parameters must be positive."
            )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.target_parameters = target_parameters

        self.embedding = TokenEmbedding(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
        )

        self.transformer = TransformerStack(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=rms_norm_eps,
            dropout=dropout,
        )

        self.final_norm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )

        self.lm_head = LMHead(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            embedding_weight=self.embedding.weight,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Forward pass.

        Input:
            input_ids: [batch_size, sequence_length]
            attention_mask: optional [batch_size, sequence_length]

        Output:
            [batch_size, sequence_length, vocab_size]
        """

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape "
                "[batch_size, sequence_length]."
            )

        if attention_mask is not None:
            if attention_mask.ndim != 2:
                raise ValueError(
                    "attention_mask must have shape "
                    "[batch_size, sequence_length]."
                )

            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "attention_mask must have the same shape "
                    "as input_ids."
                )

        sequence_length = input_ids.size(1)

        if sequence_length > self.max_position_embeddings:
            raise ValueError(
                "Sequence length exceeds "
                "max_position_embeddings."
            )

        hidden_states = self.embedding(input_ids)

        hidden_states = self.transformer(
            hidden_states
        )

        hidden_states = self.final_norm(
            hidden_states
        )

        return self.lm_head(hidden_states)

    @property
    def total_parameters(self) -> int:
        """Total number of trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    @property
    def parameter_error(self) -> int:
        """Absolute difference between actual and target parameters."""

        return abs(
            self.total_parameters
            - self.target_parameters
        )

    @property
    def parameter_error_percent(self) -> float:
        """Parameter error as a percentage of the target size."""

        return (
            self.parameter_error
            / self.target_parameters
        ) * 100.0

    def parameter_count(self) -> int:
        """Backward-compatible parameter-count method."""

        return self.total_parameters


def build_architecture(
    config: Any,
) -> PS10MModel:
    """Build PS-10M from ModelConfig."""

    return PS10MModel(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        intermediate_size=config.intermediate_size,
        max_position_embeddings=config.max_position_embeddings,
        target_parameters=config.target_parameters,
    )
