from __future__ import annotations

import pytest
import torch

from ps10m.generation.sampler import (
    apply_temperature,
    apply_top_k,
    sample_greedy,
    sample_next_token,
)
from ps10m.generation.stopping import (
    EosStoppingCriteria,
    MaxLengthStoppingCriteria,
    should_stop,
)


def test_sample_greedy():
    # Batch of 2, vocab of 4
    logits = torch.tensor([
        [0.1, 2.5, 0.3, 0.8],
        [4.0, 1.2, 0.5, 2.1],
    ])
    result = sample_greedy(logits)
    assert result.shape == (2, 1)
    assert result[0, 0].item() == 1
    assert result[1, 0].item() == 0


def test_apply_temperature():
    logits = torch.tensor([[1.0, 2.0, 4.0]])
    scaled = apply_temperature(logits, temperature=2.0)
    expected = torch.tensor([[0.5, 1.0, 2.0]])
    assert torch.allclose(scaled, expected)

    with pytest.raises(ValueError):
        apply_temperature(logits, temperature=0.0)
    with pytest.raises(ValueError):
        apply_temperature(logits, temperature=-1.0)


def test_apply_top_k():
    logits = torch.tensor([[10.0, 5.0, 2.0, 1.0, 0.0]])
    filtered = apply_top_k(logits, top_k=2)

    # Top 2 elements (10.0 and 5.0) are preserved
    assert filtered[0, 0] == 10.0
    assert filtered[0, 1] == 5.0
    # Other elements are -inf
    assert filtered[0, 2] == float("-inf")
    assert filtered[0, 3] == float("-inf")
    assert filtered[0, 4] == float("-inf")


def test_sample_next_token_greedy():
    logits = torch.tensor([[1.0, 3.0, 0.2]])
    tok = sample_next_token(logits, do_sample=False)
    assert tok.item() == 1

    tok_temp0 = sample_next_token(logits, temperature=0.0)
    assert tok_temp0.item() == 1


def test_sample_next_token_top_k():
    torch.manual_seed(123)
    # Huge gap: only indices 0 and 1 have high logits
    logits = torch.tensor([[100.0, 100.0, -100.0, -100.0]])
    for _ in range(10):
        tok = sample_next_token(logits, top_k=2, temperature=1.0)
        assert tok.item() in (0, 1)


def test_stopping_criteria():
    max_stop = MaxLengthStoppingCriteria(max_new_tokens=5)
    assert not max_stop(torch.tensor([[1]]), step=4)
    assert max_stop(torch.tensor([[1]]), step=5)

    eos_stop = EosStoppingCriteria(eos_token_id=3)
    assert not eos_stop(torch.tensor([[1]]), step=1)
    assert eos_stop(torch.tensor([[3]]), step=1)

    assert should_stop(torch.tensor([[3]]), step=2, max_new_tokens=10, eos_token_id=3)
    assert not should_stop(torch.tensor([[4]]), step=2, max_new_tokens=10, eos_token_id=3)
    assert should_stop(torch.tensor([[4]]), step=10, max_new_tokens=10, eos_token_id=3)
