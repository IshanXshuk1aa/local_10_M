from ps10m.tokenizer.statistics import (
    calculate_statistics,
)


def test_statistics():
    texts = [
        "hello",
        "world",
    ]

    encoded = [
        [1, 2],
        [3, 4],
    ]

    stats = calculate_statistics(
        texts=texts,
        encoded_texts=encoded,
        unk_id=99,
    )

    assert stats.total_characters == 10
    assert stats.total_tokens == 4
    assert stats.unknown_tokens == 0


def test_unknown_rate():
    texts = ["hello"]

    encoded = [
        [1, 99, 2]
    ]

    stats = calculate_statistics(
        texts=texts,
        encoded_texts=encoded,
        unk_id=99,
    )

    assert stats.unknown_token_rate == 1 / 3