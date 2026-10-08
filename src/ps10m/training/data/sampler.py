from __future__ import annotations

from typing import Iterator

import torch
from torch.utils.data import Sampler


class DeterministicSampler(Sampler[int]):
    """
    Deterministic dataset sampler.

    Produces the same ordering for the same:
        - dataset size
        - seed
        - epoch

    This is useful for reproducible training and checkpoint
    recovery.
    """

    def __init__(
        self,
        dataset_size: int,
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError(
                "dataset_size must be greater than zero"
            )

        if seed < 0:
            raise ValueError(
                "seed must be non-negative"
            )

        self.dataset_size = dataset_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to generate the ordering."""

        if epoch < 0:
            raise ValueError(
                "epoch must be non-negative"
            )

        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        """Generate dataset indices for the current epoch."""

        if not self.shuffle:
            return iter(range(self.dataset_size))

        generator = torch.Generator()

        generator.manual_seed(
            self.seed + self.epoch
        )

        indices = torch.randperm(
            self.dataset_size,
            generator=generator,
        ).tolist()

        return iter(indices)

    def __len__(self) -> int:
        """Return the number of sampled indices."""

        return self.dataset_size

    def state_dict(self) -> dict[str, int | bool]:
        """Return sampler state for checkpointing."""

        return {
            "dataset_size": self.dataset_size,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "epoch": self.epoch,
        }

    def load_state_dict(
        self,
        state: dict[str, int | bool],
    ) -> None:
        """Restore sampler state."""

        required_keys = {
            "dataset_size",
            "seed",
            "shuffle",
            "epoch",
        }

        missing = required_keys - state.keys()

        if missing:
            raise KeyError(
                f"Missing sampler state keys: {sorted(missing)}"
            )

        dataset_size = int(state["dataset_size"])
        seed = int(state["seed"])
        shuffle = bool(state["shuffle"])
        epoch = int(state["epoch"])

        if dataset_size <= 0:
            raise ValueError(
                "dataset_size must be greater than zero"
            )

        if seed < 0:
            raise ValueError(
                "seed must be non-negative"
            )

        if epoch < 0:
            raise ValueError(
                "epoch must be non-negative"
            )

        if dataset_size != self.dataset_size:
            raise ValueError(
                "Checkpoint dataset size does not match "
                "the current sampler"
            )

        self.seed = seed
        self.shuffle = shuffle
        self.epoch = epoch

