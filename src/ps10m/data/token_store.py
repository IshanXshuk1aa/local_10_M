from __future__ import annotations

from pathlib import Path

import torch


class TokenStore:
    """Persistent storage and loading for token IDs."""

    def __init__(
        self,
        path: str | Path,
    ) -> None:
        self.path = Path(path)

    def save(
        self,
        tokens: torch.Tensor,
    ) -> Path:
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(
                "tokens must be a torch.Tensor"
            )

        if tokens.ndim != 1:
            raise ValueError(
                "tokens must be one-dimensional"
            )

        if tokens.numel() == 0:
            raise ValueError(
                "tokens cannot be empty"
            )

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            tokens.long().contiguous(),
            self.path,
        )

        return self.path

    def load(self) -> torch.Tensor:
        if not self.path.exists():
            raise FileNotFoundError(
                self.path
            )

        tokens = torch.load(
            self.path,
            map_location="cpu",
            weights_only=False,
        )

        if not isinstance(tokens, torch.Tensor):
            raise TypeError(
                "Stored token data must be a torch.Tensor"
            )

        if tokens.ndim != 1:
            raise ValueError(
                "Stored tokens must be one-dimensional"
            )

        return tokens.long()

    def exists(self) -> bool:
        return self.path.exists()

    def __len__(self) -> int:
        return int(self.load().numel())