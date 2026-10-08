from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingConfig:
    """Configuration for PS-10M training."""

    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8

    # Training
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    max_steps: int = 1000
    warmup_steps: int = 100
    max_grad_norm: float = 1.0

    # Sequence
    max_sequence_length: int = 256

    # Checkpointing
    checkpoint_dir: Path = Path("checkpoints")
    save_every: int = 100

    # Evaluation
    eval_every: int = 100
    eval_batches: int = 20

    # Runtime
    device: str = "auto"
    seed: int = 42
    num_workers: int = 0

    # Mixed precision
    use_amp: bool = False

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive"
            )

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")

        if self.warmup_steps > self.max_steps:
            raise ValueError(
                "warmup_steps cannot exceed max_steps"
            )

        if self.max_sequence_length <= 1:
            raise ValueError(
                "max_sequence_length must be greater than 1"
            )

        if self.save_every <= 0:
            raise ValueError("save_every must be positive")

        if self.eval_every <= 0:
            raise ValueError("eval_every must be positive")

        if self.eval_batches <= 0:
            raise ValueError(
                "eval_batches must be positive"
            )

        if self.num_workers < 0:
            raise ValueError(
                "num_workers cannot be negative"
            )

        if self.max_grad_norm <= 0:
            raise ValueError(
                "max_grad_norm must be positive"
            )

        self.checkpoint_dir = Path(self.checkpoint_dir)

