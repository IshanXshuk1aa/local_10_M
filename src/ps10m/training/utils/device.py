from __future__ import annotations

import torch


def get_device(
    requested: str = "auto",
) -> torch.device:
    """
    Resolve the training device.

    Integrated GPUs exposed through PyTorch are used only if
    CUDA is actually available. Otherwise CPU is selected.
    """

    requested = requested.lower()

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
            
        try:
            import torch_directml
            if torch_directml.is_available():
                return torch_directml.device()
        except ImportError:
            pass

        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable"
            )

        return torch.device("cuda")

    if requested == "cpu":
        return torch.device("cpu")

    raise ValueError(
        f"Unsupported device: {requested}"
    )

