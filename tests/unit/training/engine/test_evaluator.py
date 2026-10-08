import math

import pytest
import torch
from torch import nn

from ps10m.training.engine.evaluator import (
    EvaluationResult,
    evaluate,
)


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
        hidden = self.embedding(input_ids)

        return self.head(hidden)


def make_batches():
    return [
        {
            "input_ids": torch.tensor(
                [[1, 2, 3, 4]],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [[1, 2, 3, 4]],
                dtype=torch.long,
            ),
        },
        {
            "input_ids": torch.tensor(
                [[5, 6, 7, 8]],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [[5, 6, 7, 8]],
                dtype=torch.long,
            ),
        },
    ]


def test_evaluate_returns_result():
    torch.manual_seed(42)

    model = TinyModel()

    result = evaluate(
        model=model,
        dataloader=make_batches(),
        device="cpu",
    )

    assert isinstance(
        result,
        EvaluationResult,
    )

    assert result.loss > 0.0
    assert result.perplexity > 1.0
    assert result.tokens == 8
    assert result.batches == 2


def test_perplexity_matches_loss():
    torch.manual_seed(42)

    model = TinyModel()

    result = evaluate(
        model=model,
        dataloader=make_batches(),
    )

    assert result.perplexity == pytest.approx(
        math.exp(result.loss),
        rel=1e-5,
    )


def test_evaluation_restores_training_mode():
    model = TinyModel()
    model.train()

    evaluate(
        model=model,
        dataloader=make_batches(),
    )

    assert model.training is True


def test_evaluation_restores_eval_mode():
    model = TinyModel()
    model.eval()

    evaluate(
        model=model,
        dataloader=make_batches(),
    )

    assert model.training is False


def test_evaluation_does_not_create_gradients():
    model = TinyModel()
    model.train()

    evaluate(
        model=model,
        dataloader=make_batches(),
    )

    for parameter in model.parameters():
        assert parameter.grad is None


def test_tuple_batches_are_supported():
    model = TinyModel()

    batches = [
        (
            torch.tensor(
                [[1, 2, 3]],
                dtype=torch.long,
            ),
            torch.tensor(
                [[1, 2, 3]],
                dtype=torch.long,
            ),
        )
    ]

    result = evaluate(
        model=model,
        dataloader=batches,
    )

    assert result.tokens == 3
    assert result.batches == 1


def test_missing_tokens_raise():
    model = TinyModel()

    with pytest.raises(ValueError):
        evaluate(
            model=model,
            dataloader=[],
        )


def test_empty_batch_raises():
    model = TinyModel()

    with pytest.raises(ValueError):
        evaluate(
            model=model,
            dataloader=[()],
        )