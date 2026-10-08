from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ps10m.data.code_dataset import CodeDataset, format_code_example, format_instruction
from ps10m.data.collator import CausalLanguageModelCollator


class DummyTokenizer:
    """Simple deterministic mock tokenizer for testing."""

    def __init__(self) -> None:
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    def encode(self, text: str) -> list[int]:
        # Simple word/char hashing to pseudo tokens >= 4
        return [4 + (ord(c) % 50) for c in text[:20]]


def test_format_instruction():
    res = format_instruction("write add", "return a + b")
    assert "<user>" in res
    assert "write add" in res
    assert "<assistant>" in res
    assert "return a + b" in res


def test_format_code_example_raw_text():
    example = {"text": "def foo(): pass"}
    assert format_code_example(example) == "def foo(): pass"


def test_format_code_example_code_key():
    example = {"code": "int x = 42;"}
    assert format_code_example(example) == "int x = 42;"


def test_format_code_example_instruction():
    example = {
        "prompt": "Write a hello world function",
        "completion": "def hello(): print('hello')",
    }
    formatted = format_code_example(example)
    assert "<user>\nWrite a hello world function\n<assistant>\ndef hello(): print('hello')" == formatted


def test_format_code_example_invalid():
    with pytest.raises(ValueError):
        format_code_example({"unknown_key": "some value"})


def test_code_dataset_from_list():
    data = [
        {"text": "def add(a, b): return a + b"},
        {"prompt": "sub", "completion": "def sub(a, b): return a - b"},
    ]
    tokenizer = DummyTokenizer()
    dataset = CodeDataset(
        data=data,
        tokenizer=tokenizer,
        max_length=32,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )

    assert len(dataset) == 2

    sample0 = dataset[0]
    assert "input_ids" in sample0
    assert "labels" in sample0
    assert "attention_mask" in sample0

    assert sample0["input_ids"].shape == (32,)
    assert sample0["labels"].shape == (32,)
    assert sample0["attention_mask"].shape == (32,)
    assert sample0["input_ids"].dtype == torch.long

    # BOS token is first
    assert sample0["input_ids"][0].item() == 2


def test_code_dataset_from_jsonl(tmp_path: Path):
    jsonl_file = tmp_path / "test.jsonl"
    records = [
        {"text": "def multiply(x, y): return x * y"},
        {"prompt": "divide", "completion": "def div(x, y): return x / y"},
    ]
    with jsonl_file.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    dataset = CodeDataset(
        data=jsonl_file,
        tokenizer=DummyTokenizer(),
        max_length=16,
    )

    assert len(dataset) == 2
    item = dataset[1]
    assert item["input_ids"].shape == (16,)


def test_code_dataset_truncation():
    long_text = "x = " + "1 + " * 100 + "0"
    data = [{"text": long_text}]
    dataset = CodeDataset(
        data=data,
        tokenizer=DummyTokenizer(),
        max_length=10,
    )

    item = dataset[0]
    assert item["input_ids"].shape == (10,)
    assert item["labels"].shape == (10,)
    assert item["attention_mask"].shape == (10,)


def test_code_dataset_mask_prompt():
    data = [{"prompt": "add numbers", "completion": "a + b"}]
    dataset = CodeDataset(
        data=data,
        tokenizer=DummyTokenizer(),
        max_length=30,
        mask_prompt=True,
    )

    item = dataset[0]
    labels = item["labels"]
    # At least the first few tokens (the prompt region) must be -100
    assert labels[0].item() == -100
    # And padding tokens at the end must also be -100
    assert labels[-1].item() == -100


def test_code_dataset_with_collator():
    data = [
        {"text": "foo()"},
        {"prompt": "bar", "completion": "def bar(): pass"},
    ]
    dataset = CodeDataset(
        data=data,
        tokenizer=DummyTokenizer(),
        max_length=20,
    )
    collator = CausalLanguageModelCollator()
    batch = collator([dataset[0], dataset[1]])

    assert batch["input_ids"].shape == (2, 20)
    assert batch["labels"].shape == (2, 20)
