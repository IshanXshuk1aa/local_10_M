import torch
from torch import nn

from ps10m.training.engine.loop import (
    TrainingConfig,
    TrainingLoop,
)
from ps10m.training.engine.trainer import Trainer
from ps10m.training.optimizer import create_optimizer


class TinyModel(nn.Module):
    def __init__(
        self,
        vocab_size=16,
        hidden_size=8,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )

        self.head = nn.Linear(
            hidden_size,
            vocab_size,
        )

    def forward(self, input_ids):
        return self.head(
            self.embedding(input_ids)
        )


def batch():
    ids = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.long,
    )

    return {
        "input_ids": ids,
        "labels": ids.clone(),
    }


def make_trainer():
    model = TinyModel()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    return Trainer(
        model=model,
        optimizer=optimizer,
        device="cpu",
    )


def test_training_config():
    config = TrainingConfig(
        max_steps=5,
    )

    assert config.max_steps == 5
    assert config.eval_interval == 0


def test_invalid_max_steps():
    try:
        TrainingConfig(max_steps=0)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError"
        )


def test_training_loop_runs():
    trainer = make_trainer()

    loop = TrainingLoop(
        trainer=trainer,
        config=TrainingConfig(
            max_steps=3,
        ),
    )

    result = loop.run(
        train_dataloader=[
            batch(),
            batch(),
            batch(),
            batch(),
        ]
    )

    assert result.steps == 3
    assert result.epochs == 1
    assert result.final_loss > 0.0


def test_training_loop_respects_max_epochs():
    trainer = make_trainer()

    loop = TrainingLoop(
        trainer=trainer,
        config=TrainingConfig(
            max_steps=10,
            max_epochs=2,
        ),
    )

    result = loop.run(
        train_dataloader=[
            batch(),
            batch(),
        ]
    )

    assert result.steps == 4
    assert result.epochs == 2


def test_evaluation_interval():
    trainer = make_trainer()

    loop = TrainingLoop(
        trainer=trainer,
        config=TrainingConfig(
            max_steps=2,
            eval_interval=2,
        ),
    )

    result = loop.run(
        train_dataloader=[
            batch(),
            batch(),
        ],
        eval_dataloader=[
            batch(),
        ],
    )

    assert result.steps == 2
    assert result.evaluation is not None
    assert result.evaluation.loss > 0.0