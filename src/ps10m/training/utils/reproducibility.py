from __future__ import annotations

import random

import numpy as np
import torch


def set_training_seed(seed: int) -> None:
    """Set deterministic random seeds."""

    if seed < 0:
        raise ValueError(
            "seed cannot be negative"
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

