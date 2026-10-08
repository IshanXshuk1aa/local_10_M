from __future__ import annotations

import pytest
import torch

from ps10m.generation.generate import generate_text, generate_tokens
from ps10m.model.architecture import PS10MModel
from ps10m.model.code_model import CodeGenerationModel


class MockCodeTokenizer:
    """Mock tokenizer mapping characters to token integers and back."""

    def __init__(self) -> None:
        self.bos_id = 2
        self.eos_id = 3
        self.pad_id = 0
        self.unk_id = 1

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, token_ids: list[int]) -> str:
        chars = [chr(t) for t in token_ids if t not in (0, 1, 2, 3) and t < 256]
        return "".join(chars)


def test_autoregressive_generation_length():
    torch.manual_seed(42)
    # Lightweight model for integration test
    model = PS10MModel(
        vocab_size=8192,
        hidden_size=256,
        num_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=688,
        max_position_embeddings=2048,
    )
    model.eval()

    prompt = torch.tensor([[10, 20, 30]], dtype=torch.long)
    max_new = 8

    output = generate_tokens(
        model=model,
        input_ids=prompt,
        max_new_tokens=max_new,
        do_sample=False,  # greedy
    )

    # Prompt length (3) + generated length (8) = 11
    assert output.shape == (1, 11)
    # The prompt prefix is strictly preserved
    assert torch.equal(output[:, :3], prompt)


def test_autoregressive_generation_eos_stopping():
    torch.manual_seed(42)
    model = PS10MModel(
        vocab_size=8192,
        hidden_size=256,
        num_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=688,
        max_position_embeddings=2048,
    )

    prompt = torch.tensor([[5, 6]], dtype=torch.long)

    # Force model forward to return high logit for EOS token (3)
    def mocked_forward(input_ids, attention_mask=None):
        batch, seq = input_ids.shape
        logits = torch.zeros((batch, seq, 8192))
        logits[:, :, 3] = 100.0  # Make token 3 (EOS) overwhelmingly favored
        return logits

    model.forward = mocked_forward

    output = generate_tokens(
        model=model,
        input_ids=prompt,
        max_new_tokens=20,
        eos_token_id=3,
        do_sample=False,
    )

    # Should stop on the very first token generated because it emits token 3 (EOS)
    assert output.shape == (1, 3)
    assert output[0, 2].item() == 3


def test_generate_text_end_to_end():
    model = PS10MModel(
        vocab_size=8192,
        hidden_size=256,
        num_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=688,
        max_position_embeddings=2048,
    )
    tokenizer = MockCodeTokenizer()

    prompt = "def add(a, b):"
    text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=5,
        temperature=0.8,
        top_k=20,
        do_sample=False,
    )

    assert isinstance(text, str)
    assert len(text) > 0


def test_code_generation_model_interface():
    # Verify backward compatibility with CodeGenerationModel.generate
    model = CodeGenerationModel(
        vocab_size=8192,
        hidden_size=256,
        num_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=688,
        max_position_embeddings=2048,
    )
    input_ids = torch.tensor([[10, 20]], dtype=torch.long)
    output = model.generate(input_ids, max_new_tokens=4, temperature=0.7, top_k=10)
    assert output.shape == (1, 6)
