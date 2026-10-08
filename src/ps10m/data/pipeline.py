from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataloader import create_dataloader
from .dataset import TokenDataset
from .code_dataset import CodeDataset
from .token_store import TokenStore


def prepare_token_dataset(
    token_path: str | Path,
    sequence_length: int,
) -> TokenDataset:
    """Load persisted tokens and construct a language-model dataset."""

    store = TokenStore(token_path)
    tokens = store.load()

    return TokenDataset(
        tokens=tokens,
        sequence_length=sequence_length,
    )


def prepare_dataloader(
    token_path: str | Path,
    sequence_length: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Build a training DataLoader from persisted token IDs."""

    dataset = prepare_token_dataset(
        token_path=token_path,
        sequence_length=sequence_length,
    )

    return create_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def create_token_file(
    token_path: str | Path,
    tokens: torch.Tensor,
) -> Path:
    """Persist token IDs for later training."""

    store = TokenStore(token_path)

    return store.save(tokens)

def prepare_code_dataset(
    dataset_path: str | Path,
    tokenizer,
    sequence_length: int,
) -> CodeDataset:
    """Load a code dataset for causal language-model training."""

    return CodeDataset(
        path=dataset_path,
        tokenizer=tokenizer,
        sequence_length=sequence_length,
    )


def prepare_code_dataloader(
    dataset_path: str | Path,
    tokenizer,
    sequence_length: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Build a DataLoader for code-generation training."""

    dataset = prepare_code_dataset(
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        sequence_length=sequence_length,
    )

    return create_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

