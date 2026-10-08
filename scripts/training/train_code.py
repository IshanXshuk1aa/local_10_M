from pathlib import Path

import torch

from ps10m.data.pipeline import prepare_code_dataloader
from ps10m.model import PS10MModel
from ps10m.training.config import TrainingConfig
from ps10m.training.optimizer import create_optimizer
from ps10m.training.scheduler import create_cosine_scheduler
from ps10m.training.trainer import Trainer


DATASET_PATH = Path("data/code/train.jsonl")
TOKENIZER_PATH = Path("artifacts/tokenizer/ps10m.model")


def main() -> None:
    from ps10m.tokenizer import SentencePieceTokenizer

    config = TrainingConfig(
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=5,
        warmup_steps=1,
        max_sequence_length=64,
        save_every=100,
        eval_every=100,
        num_workers=0,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    tokenizer = SentencePieceTokenizer(
        TOKENIZER_PATH
    )

    dataloader = prepare_code_dataloader(
        path=DATASET_PATH,
        tokenizer=tokenizer,
        sequence_length=config.max_sequence_length,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )

    model = PS10MModel(
        vocab_size=tokenizer.vocab_size,
        hidden_size=288,
        num_layers=10,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=736,
        max_position_embeddings=config.max_sequence_length,
    )

    optimizer = create_optimizer(
        model=model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.eps,
    )

    scheduler = create_cosine_scheduler(
        optimizer=optimizer,
        warmup_steps=config.warmup_steps,
        total_steps=config.max_steps,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=dataloader,
        config=config,
        device=device,
    )

    print(f"device: {device}")
    print(f"vocab_size: {tokenizer.vocab_size}")
    print(f"parameters: {model.total_parameters:,}")

    state = trainer.train()

    print(
        f"training complete: "
        f"steps={state.step}, "
        f"tokens={state.tokens_seen}"
    )


if __name__ == "__main__":
    main()
