import torch
import pytest

from ps10m.data.token_store import TokenStore


def test_token_store_roundtrip(tmp_path):
    path = tmp_path / "tokens.pt"

    store = TokenStore(path)

    tokens = torch.tensor(
        [1, 2, 3, 4, 5],
        dtype=torch.long,
    )

    saved = store.save(tokens)

    assert saved == path
    assert store.exists()
    assert len(store) == 5

    loaded = store.load()

    assert torch.equal(
        loaded,
        tokens,
    )


def test_token_store_converts_dtype(tmp_path):
    store = TokenStore(
        tmp_path / "tokens.pt"
    )

    tokens = torch.tensor(
        [1, 2, 3],
        dtype=torch.int32,
    )

    store.save(tokens)

    loaded = store.load()

    assert loaded.dtype == torch.long


def test_token_store_rejects_empty_tokens(tmp_path):
    store = TokenStore(
        tmp_path / "tokens.pt"
    )

    with pytest.raises(ValueError):
        store.save(torch.tensor([]))


def test_token_store_rejects_non_tensor(tmp_path):
    store = TokenStore(
        tmp_path / "tokens.pt"
    )

    with pytest.raises(TypeError):
        store.save([1, 2, 3])


def test_missing_token_store(tmp_path):
    store = TokenStore(
        tmp_path / "missing.pt"
    )

    with pytest.raises(FileNotFoundError):
        store.load()