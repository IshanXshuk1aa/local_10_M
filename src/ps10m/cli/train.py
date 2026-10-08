from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ps10m.config import load_model_config
from ps10m.data.pipeline import prepare_dataloader
from ps10m.model.architecture import build_architecture
from ps10m.training.checkpoint import save_checkpoint
from ps10m.training.engine.trainer import Trainer
from ps10m.training.loss import causal_language_model_loss
from ps10m.training.optimizer import create_optimizer
from ps10m.training.state import TrainingState


def run_training(
    config_path: str | Path,
    token_path: str | Path,
    checkpoint_path: str | Path,
    steps: int = 10,
    batch_size: int = 2,
    sequence_length: int = 16,
    learning_rate: float = 1e-4,
    device: str = "cpu",
) -> TrainingState:
    if steps <= 0:
        raise ValueError("steps must be positive")

    config = load_model_config(
        config_path
    )

    torch_device = torch.device(device)

    dataloader = prepare_dataloader(
        token_path=token_path,
        sequence_length=sequence_length,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_architecture(config)

    model.to(torch_device)
    model.train()

    optimizer = create_optimizer(
        model=model,
        learning_rate=learning_rate,
    )

    state = TrainingState()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        state=state,
        device=torch_device,
    )

    data_iterator = iter(dataloader)

    while trainer.state.step < steps:
        try:
            batch = next(data_iterator)
        except StopIteration:
            data_iterator = iter(dataloader)
            batch = next(data_iterator)

        input_ids = batch["input_ids"].to(
            torch_device
        )

        labels = batch["labels"].to(
            torch_device
        )

        trainer.optimizer.zero_grad(
            set_to_none=True
        )

        outputs = trainer.model(
            input_ids=input_ids
        )

        if isinstance(outputs, torch.Tensor):
            logits = outputs
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        elif isinstance(outputs, dict):
            logits = outputs["logits"]
        else:
            raise TypeError(
                f"Unsupported model output type: "
                f"{type(outputs)}"
            )

        loss = causal_language_model_loss(
            logits=logits,
            labels=labels,
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Training produced a non-finite loss"
            )

        loss.backward()

        trainer.optimizer.step()

        trainer.state.advance(
            tokens=int(labels.numel())
        )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        state=state,
    )

    return state


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the PS10M language model."
    )

    parser.add_argument(
        "--config",
        default="configs/model/ps10m.yaml",
    )

    parser.add_argument(
        "--tokens",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/ps10m.pt",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--sequence-length",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    state = run_training(
        config_path=args.config,
        token_path=args.tokens,
        checkpoint_path=args.checkpoint,
        steps=args.steps,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        learning_rate=args.learning_rate,
        device=args.device,
    )

    print(
        f"Training complete: "
        f"steps={state.step}, "
        f"tokens_seen={state.tokens_seen}"
    )


if __name__ == "__main__":
    main()