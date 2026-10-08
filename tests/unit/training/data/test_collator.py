import torch
import pytest

from ps10m.data.collator import (
    CausalLanguageModelCollator,
)


def test_collator_stacks_examples():
    collator = CausalLanguageModelCollator()

    examples = [
        {
            "input_ids": torch.tensor([1, 2, 3]),
            "labels": torch.tensor([2, 3, 4]),
        },
        {
            "input_ids": torch.tensor([5, 6, 7]),
            "labels": torch.tensor([6, 7, 8]),
        },
    ]

    result = collator(examples)

    assert result["input_ids"].shape == (2, 3)
    assert result["labels"].shape == (2, 3)


def test_collator_preserves_values():
    collator = CausalLanguageModelCollator()

    examples = [
        {
            "input_ids": torch.tensor([1, 2]),
            "labels": torch.tensor([2, 3]),
        }
    ]

    result = collator(examples)

    assert torch.equal(
        result["input_ids"],
        torch.tensor([[1, 2]]),
    )

    assert torch.equal(
        result["labels"],
        torch.tensor([[2, 3]]),
    )


def test_collator_rejects_empty_examples():
    collator = CausalLanguageModelCollator()

    with pytest.raises(ValueError):
        collator([])