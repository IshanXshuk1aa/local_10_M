import pytest

from ps10m.training.data.sampler import (
    DeterministicSampler,
)


def test_sampler_length() -> None:
    sampler = DeterministicSampler(
        dataset_size=10,
    )

    assert len(sampler) == 10


def test_sampler_indices() -> None:
    sampler = DeterministicSampler(
        dataset_size=10,
        shuffle=False,
    )

    assert list(sampler) == list(range(10))


def test_deterministic_order() -> None:
    sampler_a = DeterministicSampler(
        dataset_size=20,
        seed=123,
        shuffle=True,
    )

    sampler_b = DeterministicSampler(
        dataset_size=20,
        seed=123,
        shuffle=True,
    )

    assert list(sampler_a) == list(sampler_b)


def test_different_seed_changes_order() -> None:
    sampler_a = DeterministicSampler(
        dataset_size=20,
        seed=123,
        shuffle=True,
    )

    sampler_b = DeterministicSampler(
        dataset_size=20,
        seed=456,
        shuffle=True,
    )

    assert list(sampler_a) != list(sampler_b)


def test_epoch_changes_order() -> None:
    sampler = DeterministicSampler(
        dataset_size=20,
        seed=123,
        shuffle=True,
    )

    first = list(sampler)

    sampler.set_epoch(1)

    second = list(sampler)

    assert first != second


def test_same_epoch_is_reproducible() -> None:
    sampler = DeterministicSampler(
        dataset_size=20,
        seed=123,
        shuffle=True,
    )

    sampler.set_epoch(5)

    first = list(sampler)
    second = list(sampler)

    assert first == second


def test_epoch_zero() -> None:
    sampler = DeterministicSampler(
        dataset_size=10,
    )

    sampler.set_epoch(0)

    assert sampler.epoch == 0


def test_invalid_dataset_size() -> None:
    with pytest.raises(ValueError):
        DeterministicSampler(
            dataset_size=0,
        )


def test_invalid_seed() -> None:
    with pytest.raises(ValueError):
        DeterministicSampler(
            dataset_size=10,
            seed=-1,
        )


def test_invalid_epoch() -> None:
    sampler = DeterministicSampler(
        dataset_size=10,
    )

    with pytest.raises(ValueError):
        sampler.set_epoch(-1)


def test_state_roundtrip() -> None:
    original = DeterministicSampler(
        dataset_size=20,
        seed=123,
        shuffle=True,
    )

    original.set_epoch(7)

    state = original.state_dict()

    restored = DeterministicSampler(
        dataset_size=20,
        seed=999,
        shuffle=False,
    )

    restored.load_state_dict(state)

    assert restored.dataset_size == 20
    assert restored.seed == 123
    assert restored.shuffle is True
    assert restored.epoch == 7

    assert list(restored) == list(original)


def test_state_missing_key() -> None:
    sampler = DeterministicSampler(
        dataset_size=10,
    )

    with pytest.raises(KeyError):
        sampler.load_state_dict(
            {
                "dataset_size": 10,
            }
        )


def test_state_dataset_mismatch() -> None:
    sampler = DeterministicSampler(
        dataset_size=10,
    )

    with pytest.raises(ValueError):
        sampler.load_state_dict(
            {
                "dataset_size": 20,
                "seed": 42,
                "shuffle": True,
                "epoch": 0,
            }
        )

