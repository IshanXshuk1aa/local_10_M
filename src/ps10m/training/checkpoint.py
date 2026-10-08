from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer

from .state import TrainingState


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: object | None,
    state: TrainingState,
) -> Path:
    """Save a complete training checkpoint."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "state": {
            "step": state.step,
            "epoch": state.epoch,
            "tokens_seen": state.tokens_seen,
            "best_eval_loss": state.best_eval_loss,
        },
    }

    if scheduler is not None:
        checkpoint["scheduler"] = (
            scheduler.state_dict()
        )

    torch.save(
        checkpoint,
        path,
    )

    return path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: object | None = None,
    map_location: str | torch.device = "cpu",
) -> TrainingState:
    """Load a checkpoint and restore model, optimizer, scheduler, and training state."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise KeyError(
            "Checkpoint is missing required key: 'model'"
        )

    model.load_state_dict(
        checkpoint["model"]
    )

    if optimizer is not None:
        if "optimizer" not in checkpoint:
            raise KeyError(
                "Checkpoint is missing required key: 'optimizer'"
            )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

    if (
        scheduler is not None
        and "scheduler" in checkpoint
    ):
        scheduler.load_state_dict(
            checkpoint["scheduler"]
        )

    if "state" not in checkpoint:
        raise KeyError(
            "Checkpoint is missing required key: 'state'"
        )

    saved_state = checkpoint["state"]

    return TrainingState(
        step=saved_state["step"],
        epoch=saved_state["epoch"],
        tokens_seen=saved_state["tokens_seen"],
        best_eval_loss=saved_state["best_eval_loss"],
    )
