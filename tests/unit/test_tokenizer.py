from __future__ import annotations

from pathlib import Path
import pytest

from ps10m.tokenizer.sentencepiece import SentencePieceTokenizer

TOKENIZER_MODEL = Path("artifacts/tokenizer/ps10m.model")


@pytest.mark.skipif(not TOKENIZER_MODEL.exists(), reason="Tokenizer model not yet generated")
def test_tokenizer_properties():
    tok = SentencePieceTokenizer(TOKENIZER_MODEL)
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.bos_id == 2
    assert tok.eos_id == 3
    assert tok.vocab_size in (1012, 8192)


@pytest.mark.skipif(not TOKENIZER_MODEL.exists(), reason="Tokenizer model not yet generated")
def test_tokenizer_encode_decode():
    tok = SentencePieceTokenizer(TOKENIZER_MODEL)
    text = "def add(a, b): return a + b"
    tokens = tok.encode(text, add_bos=True, add_eos=True)
    assert tokens[0] == tok.bos_id
    assert tokens[-1] == tok.eos_id
    decoded = tok.decode(tokens)
    assert "add" in decoded
