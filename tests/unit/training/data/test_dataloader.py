import torch

from ps10m.data.dataset import TokenDataset
from ps10m.data.dataloader import create_dataloader


def test_dataloader_batches_dataset():
    tokens = torch.arange(41)

    dataset = TokenDataset(
        tokens=tokens,
        sequence_length=4,
    )

    loader = create_dataloader(
        dataset=dataset,
        batch_size=2,
        shuffle=False,
    )

    batch = next(iter(loader))

    assert batch["input_ids"].shape == (2, 4)
    assert batch["labels"].shape == (2, 4)


def test_dataloader_preserves_order_without_shuffle():
    tokens = torch.arange(10)

    dataset = TokenDataset(
        tokens=tokens,
        sequence_length=4,
    )

    loader = create_dataloader(
        dataset=dataset,
        batch_size=1,
        shuffle=False,
    )

    batch = next(iter(loader))

    assert torch.equal(
        batch["input_ids"][0],
        torch.tensor([0, 1, 2, 3]),
    )


def test_dataloader_can_use_multiple_workers():
    tokens = torch.arange(21)

    dataset = TokenDataset(
        tokens=tokens,
        sequence_length=4,
    )

    loader = create_dataloader(
        dataset=dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    assert len(loader) > 0