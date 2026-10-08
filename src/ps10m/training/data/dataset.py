from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset


class TokenSequenceDataset(Dataset[Tensor]):
    """
    Dataset for pre-tokenized language-model training sequences.

    Each item is a fixed-length tensor of token IDs.

    Expected input:
        [
            [token_1, token_2, ...],
            [token_1, token_2, ...],
            ...
        ]

    or a tensor with shape:

        [num_sequences, sequence_length]
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]] | Tensor,
        sequence_length: int,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError(
                "sequence_length must be greater than zero"
            )

        if isinstance(sequences, Tensor):
            if sequences.ndim != 2:
                raise ValueError(
                    "Tensor sequences must have shape "
                    "[num_sequences, sequence_length]"
                )

            if sequences.dtype != torch.long:
                sequences = sequences.to(
                    dtype=torch.long
                )

            if sequences.shape[1] != sequence_length:
                raise ValueError(
                    "Sequence length does not match "
                    f"expected value {sequence_length}"
                )

            self._sequences = sequences.contiguous()

        else:
            if len(sequences) == 0:
                raise ValueError(
                    "Dataset cannot be empty"
                )

            converted = []

            for sequence in sequences:
                if len(sequence) != sequence_length:
                    raise ValueError(
                        "Every sequence must have exactly "
                        f"{sequence_length} tokens"
                    )

                converted.append(
                    list(sequence)
                )

            self._sequences = torch.tensor(
                converted,
                dtype=torch.long,
            )

        if self._sequences.shape[0] == 0:
            raise ValueError(
                "Dataset cannot contain zero sequences"
            )

    def __len__(self) -> int:
        """Return the number of training sequences."""

        return self._sequences.shape[0]

    def __getitem__(self, index: int) -> Tensor:
        """Return one tokenized training sequence."""

        if not isinstance(index, int):
            raise TypeError(
                "Dataset index must be an integer"
            )

        return self._sequences[index]

    @property
    def sequence_length(self) -> int:
        """Return the fixed sequence length."""

        return self._sequences.shape[1]

    @property
    def num_sequences(self) -> int:
        """Return the number of stored sequences."""

        return self._sequences.shape[0]

    @property
    def token_count(self) -> int:
        """Return the total number of tokens."""

        return int(self._sequences.numel())

    def get_all(self) -> Tensor:
        """
        Return the complete dataset tensor.

        The returned tensor shares storage with the dataset.
        """

        return self._sequences


def load_token_sequences(
    path: str | Path,
    sequence_length: int,
) -> TokenSequenceDataset:
    """
    Load pre-tokenized sequences from a PyTorch file.

    Supported formats:

    1. Tensor:
       [num_sequences, sequence_length]

    2. Dictionary containing:
       {"input_ids": Tensor}

    3. Dictionary containing:
       {"sequences": Tensor}
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    if sequence_length <= 0:
        raise ValueError(
            "sequence_length must be greater than zero"
        )

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(data, Tensor):
        sequences = data

    elif isinstance(data, dict):
        if "input_ids" in data:
            sequences = data["input_ids"]
        elif "sequences" in data:
            sequences = data["sequences"]
        else:
            raise KeyError(
                "Dataset file must contain either "
                "'input_ids' or 'sequences'"
            )

    else:
        raise TypeError(
            "Unsupported dataset format: "
            f"{type(data).__name__}"
        )

    return TokenSequenceDataset(
        sequences=sequences,
        sequence_length=sequence_length,
    )

