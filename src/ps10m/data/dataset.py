from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


class TokenDataset(Dataset):
    """Dataset containing fixed-length token sequences."""

    def __init__(
        self,
        tokens: torch.Tensor,
        sequence_length: int,
    ) -> None:
        if not isinstance(tokens, torch.Tensor):
            raise TypeError("tokens must be a torch.Tensor")

        if tokens.ndim != 1:
            raise ValueError(
                "tokens must be a one-dimensional tensor"
            )

        if sequence_length <= 0:
            raise ValueError(
                "sequence_length must be greater than zero"
            )

        if tokens.numel() <= sequence_length:
            raise ValueError(
                "tokens must contain more than "
                "sequence_length elements"
            )

        self.tokens = tokens.long()
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return (
            self.tokens.numel()
            // self.sequence_length
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = index * self.sequence_length
        end = start + self.sequence_length + 1

        sequence = self.tokens[start:end]

        if sequence.numel() < self.sequence_length + 1:
            raise IndexError(index)

        return {
            "input_ids": sequence[:-1],
            "labels": sequence[1:],
        }


def load_token_file(
    path: str | Path,
) -> torch.Tensor:
    """Load a tensor containing token IDs."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    tokens = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(tokens, torch.Tensor):
        raise TypeError(
            "Token file must contain a torch.Tensor"
        )

    return tokens.long()