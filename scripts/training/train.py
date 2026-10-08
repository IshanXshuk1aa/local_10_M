from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from ps10m.config import load_model_config
from ps10m.data.code_dataset import CodeDataset
from ps10m.data.collator import CausalLanguageModelCollator
from ps10m.model.architecture import build_architecture
from ps10m.tokenizer.sentencepiece import SentencePieceTokenizer
from ps10m.training.callbacks import LoggingCallback
from ps10m.training.config import TrainingConfig
from ps10m.training.optimizer import create_optimizer
from ps10m.training.scheduler import create_cosine_scheduler
from ps10m.training.trainer import Trainer
from ps10m.training.utils.device import get_device
from ps10m.training.utils.reproducibility import set_training_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PS-10M Code Generation Model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/model/ps10m.yaml"),
        help="Path to model configuration YAML",
    )
    parser.add_argument(
        "--train-data",
        type=Path,
        default=Path("data/code/splits/train.jsonl"),
        help="Path to training data JSONL",
    )
    parser.add_argument(
        "--val-data",
        type=Path,
        default=Path("data/code/splits/validation.jsonl"),
        help="Path to validation data JSONL",
    )
    parser.add_argument(
        "--tokenizer-model",
        type=Path,
        default=Path("artifacts/tokenizer/ps10m.model"),
        help="Path to SentencePiece model file",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Maximum training steps",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Warmup steps (default: min(steps, max(1, steps // 10)))",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Training batch size",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=128,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Peak learning rate",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    set_training_seed(args.seed)
    device = get_device(args.device)
    print(f"Executing PS-10M training on device={device}")

    # 1. Load Model Config & Instantiate Model
    if not args.config.exists():
        raise FileNotFoundError(f"Model config not found: {args.config}")

    model_config = load_model_config(args.config)
    print(f"Building PS-10M model: {model_config.name} (target={model_config.target_parameters} params)")
    model = build_architecture(model_config)
    print(f"Model parameters: {model.total_parameters}")

    # 2. Tokenizer & Dataset
    tokenizer = None
    if args.tokenizer_model.exists():
        tokenizer = SentencePieceTokenizer(args.tokenizer_model)
        print(f"Loaded tokenizer with vocab={tokenizer.vocab_size}")

    if not args.train_data.exists():
        raise FileNotFoundError(f"Training data not found: {args.train_data}")

    train_dataset = CodeDataset(
        data=args.train_data,
        tokenizer=tokenizer,
        max_length=args.sequence_length,
    )
    print(f"Loaded {len(train_dataset)} training examples")

    collator = CausalLanguageModelCollator()
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    eval_loader = None
    if args.val_data.exists():
        val_dataset = CodeDataset(
            data=args.val_data,
            tokenizer=tokenizer,
            max_length=args.sequence_length,
        )
        eval_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collator,
        )

    # 3. Training Loop Setup
    warmup_steps = (
        args.warmup_steps
        if args.warmup_steps is not None
        else min(args.steps, max(1, args.steps // 10))
    )

    training_config = TrainingConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_steps=args.steps,
        warmup_steps=warmup_steps,
        max_sequence_length=args.sequence_length,
        gradient_accumulation_steps=1,
        save_every=max(1, args.steps // 2),
        eval_every=max(1, args.steps // 2),
        eval_batches=5,
    )

    optimizer = create_optimizer(model, learning_rate=args.learning_rate)
    scheduler = create_cosine_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=args.steps,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        config=training_config,
        device=device,
        eval_loader=eval_loader,
        callbacks=[LoggingCallback()],
    )

    print("Starting training loop...")
    final_state = trainer.train()
    print(f"Training complete at step {final_state.step}. Best eval loss: {final_state.best_eval_loss}")


if __name__ == "__main__":
    main()
