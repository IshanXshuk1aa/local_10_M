from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LanguageModelBatch:
    """
    Batch used for causal language-model training.

    input_ids:
        Tokens presented to the model.

    labels:
        Target tokens used by the language-model loss.

    attention_mask:
        Mask indicating valid token positions.
    """

    input_ids: Tensor
    labels: Tensor
    attention_mask: Tensor

    def to(
        self,
        device: torch.device | str,
    ) -> "LanguageModelBatch":
        """Move the complete batch to a device."""

        return LanguageModelBatch(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            attention_mask=self.attention_mask.to(device),
        )


class CausalLMCollator:
    """
    Collate fixed-length token sequences for causal language modeling.

    For a sequence:

        [A, B, C, D]

    the model receives:

        input_ids = [A, B, C]

    and predicts:

        labels = [B, C, D]

    Therefore the model learns to predict the next token at
    every position.
    """

    def __init__(
        self,
        pad_token_id: int | None = None,
    ) -> None:
        if pad_token_id is not None and pad_token_id < 0:
            raise ValueError(
                "pad_token_id must be non-negative"
            )

        self.pad_token_id = pad_token_id

    def __call__(
        self,
        sequences: list[Tensor] | tuple[Tensor, ...],
    ) -> LanguageModelBatch:
        """Convert token sequences into a training batch."""

        if len(sequences) == 0:
            raise ValueError(
                "Cannot collate an empty batch"
            )

        normalized = []

        for sequence in sequences:
            if not isinstance(sequence, Tensor):
                raise TypeError(
                    "Every sequence must be a torch.Tensor"
                )

            if sequence.ndim != 1:
                raise ValueError(
                    "Every sequence must be one-dimensional"
                )

            if sequence.numel() < 2:
                raise ValueError(
                    "Every sequence must contain at least "
                    "two tokens"
                )

            if sequence.dtype != torch.long:
                sequence = sequence.to(
                    dtype=torch.long
                )

            normalized.append(sequence)

        sequence_lengths = {
            int(sequence.numel())
            for sequence in normalized
        }

        if len(sequence_lengths) != 1:
            raise ValueError(
                "All sequences must have the same length"
            )

        input_ids = torch.stack(
            [
                sequence[:-1]
                for sequence in normalized
            ],
            dim=0,
        )

        labels = torch.stack(
            [
                sequence[1:]
                for sequence in normalized
            ],
            dim=0,
        )

        attention_mask = torch.ones_like(
            input_ids,
            dtype=torch.long,
        )

        return LanguageModelBatch(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )
