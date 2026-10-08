import torch
from torch import nn

from ps10m.training.engine.trainer import (
    Trainer,
    TrainingStepResult,
)
from ps10m.training.optimizer import create_optimizer
from ps10m.training.state import TrainingState


class TinyModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16,
        hidden_size: int = 8,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.head = nn.Linear(
            hidden_size,
            vocab_size,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.head(
            self.embedding(input_ids)
        )


def make_batch():
    input_ids = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.long,
    )

    return {
        "input_ids": input_ids,
        "labels": input_ids.clone(),
    }


def test_trainer_initializes():
    model = TinyModel()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )

    assert trainer.model is model
    assert trainer.optimizer is optimizer
    assert isinstance(
        trainer.state,
        TrainingState,
    )


def test_train_step_returns_result():
    torch.manual_seed(42)

    model = TinyModel()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )

    result = trainer.train_step(
        make_batch()
    )

    assert isinstance(
        result,
        TrainingStepResult,
    )

    assert result.loss > 0.0
    assert result.tokens == 4


def test_train_step_advances_state():
    model = TinyModel()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )

    assert trainer.state.step == 0
    assert trainer.state.tokens_seen == 0

    trainer.train_step(
        make_batch()
    )

    assert trainer.state.step == 1
    assert trainer.state.tokens_seen == 4


def test_train_epoch():
    model = TinyModel()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )

    batches = [
        make_batch(),
        make_batch(),
    ]

    loss = trainer.train_epoch(
        batches
    )

    assert loss > 0.0
    assert trainer.state.step == 2
    assert trainer.state.tokens_seen == 8


def test_evaluate():
    model = TinyModel()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )

    result = trainer.evaluate(
        [make_batch()]
    )

    assert result.loss > 0.0
    assert result.perplexity > 1.0
    assert result.tokens == 4


def test_empty_epoch_raises():
    model = TinyModel()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )

    try:
        trainer.train_epoch([])
    except ValueError as exc:
        assert "no tokens" in str(exc)
    else:
        raise AssertionError(
            "Expected ValueError"
        )
