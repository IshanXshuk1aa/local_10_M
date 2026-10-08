import torch

from ps10m.data.pipeline import (
    create_token_file,
    prepare_dataloader,
    prepare_token_dataset,
)


def test_prepare_token_dataset(tmp_path):
    path = tmp_path / "tokens.pt"

    tokens = torch.arange(21)

    create_token_file(
        path,
        tokens,
    )

    dataset = prepare_token_dataset(
        token_path=path,
        sequence_length=4,
    )

    assert len(dataset) == 5

    item = dataset[0]

    assert item["input_ids"].shape == (4,)
    assert item["labels"].shape == (4,)


def test_prepare_dataloader(tmp_path):
    path = tmp_path / "tokens.pt"

    tokens = torch.arange(41)

    create_token_file(
        path,
        tokens,
    )

    loader = prepare_dataloader(
        token_path=path,
        sequence_length=4,
        batch_size=2,
        shuffle=False,
    )

    batch = next(iter(loader))

    assert batch["input_ids"].shape == (2, 4)
    assert batch["labels"].shape == (2, 4)


def test_create_token_file(tmp_path):
    path = tmp_path / "tokens.pt"

    tokens = torch.tensor(
        [1, 2, 3, 4],
        dtype=torch.long,
    )

    result = create_token_file(
        path,
        tokens,
    )

    assert result.exists()

    loaded = torch.load(
        result,
        map_location="cpu",
        weights_only=False,
    )

    assert torch.equal(
        loaded,
        tokens,
    )