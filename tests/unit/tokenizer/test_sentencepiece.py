from pathlib import Path

import pytest
import sentencepiece as spm

from ps10m.tokenizer import (
    SentencePieceTokenizer,
)


def create_test_tokenizer(
    tmp_path: Path,
) -> Path:
    corpus = tmp_path / "corpus.txt"

    corpus.write_text(
        "\n".join(
            [
                "hello world",
                "hello tokenizer",
                "this is a test",
                "this is another test",
                "language models use tokens",
                "PS10M is a small language model",
            ]
        ),
        encoding="utf-8",
    )

    prefix = tmp_path / "test_tokenizer"

    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=64,
        model_type="BPE",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        hard_vocab_limit=False,
    )

    return prefix.with_suffix(".model")


def test_tokenizer_loads(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    assert tokenizer.vocab_size > 0


def test_special_token_ids(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    assert tokenizer.pad_id == 0
    assert tokenizer.unk_id == 1
    assert tokenizer.bos_id == 2
    assert tokenizer.eos_id == 3


def test_encode_returns_ids(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    ids = tokenizer.encode(
        "hello world"
    )

    assert isinstance(ids, list)
    assert len(ids) > 0
    assert all(
        isinstance(token_id, int)
        for token_id in ids
    )


def test_encode_with_special_tokens(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    ids = tokenizer.encode(
        "hello world",
        add_bos=True,
        add_eos=True,
    )

    assert ids[0] == tokenizer.bos_id
    assert ids[-1] == tokenizer.eos_id


def test_decode_roundtrip(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    text = "hello world"

    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    assert decoded == text


def test_batch_encoding(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    result = tokenizer.encode_batch(
        [
            "hello world",
            "this is a test",
        ]
    )

    assert len(result) == 2
    assert all(
        isinstance(ids, list)
        for ids in result
    )


def test_batch_decoding(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    texts = [
        "hello world",
        "this is a test",
    ]

    encoded = tokenizer.encode_batch(
        texts
    )

    decoded = tokenizer.decode_batch(
        encoded
    )

    assert decoded == texts


def test_token_id_conversion(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    token_id = tokenizer.token_to_id(
        "<pad>"
    )

    assert token_id == 0
    assert tokenizer.id_to_token(
        token_id
    ) == "<pad>"


def test_missing_model():
    with pytest.raises(FileNotFoundError):
        SentencePieceTokenizer(
            "does_not_exist.model"
        )


def test_invalid_text_type(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    with pytest.raises(TypeError):
        tokenizer.encode(123)


def test_invalid_token_id(tmp_path):
    model_path = create_test_tokenizer(
        tmp_path
    )

    tokenizer = SentencePieceTokenizer(
        model_path
    )

    with pytest.raises(ValueError):
        tokenizer.id_to_token(
            tokenizer.vocab_size
        )