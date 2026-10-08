import math

import pytest

from ps10m.training.engine.metrics import (
    TrainingMetrics,
)


def test_metrics_start_empty():
    metrics = TrainingMetrics()

    assert metrics.total_loss == 0.0
    assert metrics.total_tokens == 0
    assert metrics.total_steps == 0
    assert metrics.mean_loss == 0.0
    assert metrics.perplexity == 1.0


def test_metrics_update():
    metrics = TrainingMetrics()

    metrics.update(
        loss=2.0,
        tokens=10,
        examples=2,
    )

    assert metrics.total_loss == 20.0
    assert metrics.total_tokens == 10
    assert metrics.total_steps == 1
    assert metrics.total_examples == 2
    assert metrics.mean_loss == 2.0
    assert metrics.perplexity == pytest.approx(
        math.exp(2.0)
    )


def test_metrics_are_token_weighted():
    metrics = TrainingMetrics()

    metrics.update(
        loss=1.0,
        tokens=10,
    )

    metrics.update(
        loss=3.0,
        tokens=30,
    )

    assert metrics.total_tokens == 40
    assert metrics.mean_loss == pytest.approx(2.5)


def test_invalid_loss_rejected():
    metrics = TrainingMetrics()

    with pytest.raises(ValueError):
        metrics.update(
            loss=float("nan"),
            tokens=10,
        )


def test_invalid_tokens_rejected():
    metrics = TrainingMetrics()

    with pytest.raises(ValueError):
        metrics.update(
            loss=1.0,
            tokens=0,
        )


def test_negative_examples_rejected():
    metrics = TrainingMetrics()

    with pytest.raises(ValueError):
        metrics.update(
            loss=1.0,
            tokens=10,
            examples=-1,
        )


def test_reset():
    metrics = TrainingMetrics()

    metrics.update(
        loss=2.0,
        tokens=10,
        examples=1,
    )

    metrics.reset()

    assert metrics.total_loss == 0.0
    assert metrics.total_tokens == 0
    assert metrics.total_steps == 0
    assert metrics.total_examples == 0
    assert metrics.mean_loss == 0.0


def test_state_roundtrip():
    metrics = TrainingMetrics()

    metrics.update(
        loss=1.5,
        tokens=20,
        examples=2,
    )

    state = metrics.state_dict()

    restored = TrainingMetrics()
    restored.load_state_dict(state)

    assert restored.total_loss == metrics.total_loss
    assert restored.total_tokens == metrics.total_tokens
    assert restored.total_steps == metrics.total_steps
    assert restored.total_examples == metrics.total_examples
    assert restored.mean_loss == metrics.mean_loss
    assert restored.perplexity == pytest.approx(
        metrics.perplexity
    )