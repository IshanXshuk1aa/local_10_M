from __future__ import annotations

from torch.utils.data import DataLoader, Dataset

from .collator import CausalLanguageModelCollator


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create the training DataLoader."""

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero"
        )

    if num_workers < 0:
        raise ValueError(
            "num_workers cannot be negative"
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=CausalLanguageModelCollator(),
        drop_last=False,
    )