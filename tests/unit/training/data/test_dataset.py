import torch
import pytest

from ps10m.data.dataset import TokenDataset


def test_dataset_length():
    tokens = torch.arange(21)

    dataset = TokenDataset(
        tokens=tokens,
        sequence_length=4,
    )

    assert len(dataset) == 5


def test_dataset_returns_input_and_labels():
    tokens = torch.arange(10)

    dataset = TokenDataset(
        tokens=tokens,
        sequence_length=4,
    )

    item = dataset[0]

    assert torch.equal(
        item["input_ids"],
        torch.tensor([0, 1, 2, 3]),
    )

    assert torch.equal(
        item["labels"],
        torch.tensor([1, 2, 3, 4]),
    )


def test_dataset_requires_one_dimensional_tensor():
    with pytest.raises(ValueError):
        TokenDataset(
            tokens=torch.zeros(2, 4),
            sequence_length=4,
        )


def test_dataset_requires_positive_sequence_length():
    with pytest.raises(ValueError):
        TokenDataset(
            tokens=torch.arange(10),
            sequence_length=0,
        )


def test_dataset_requires_enough_tokens():
    with pytest.raises(ValueError):
        TokenDataset(
            tokens=torch.arange(4),
            sequence_length=4,
        )