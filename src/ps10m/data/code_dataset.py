from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset


def format_instruction(prompt: str, completion: str) -> str:
    """
    Format prompt and completion into a consistent instruction representation.
    Uses special user and assistant delimiters.
    """
    return f"<user>\n{prompt.strip()}\n<assistant>\n{completion.strip()}"


def format_code_example(example: dict[str, Any]) -> str:
    """
    Extract and format code or instruction text from an example record.

    Supported keys:
      - 'text': raw text / code
      - 'code': raw code
      - 'prompt' and 'completion': instruction-tuning example
    """
    if "text" in example:
        return str(example["text"])
    elif "code" in example:
        return str(example["code"])
    elif "prompt" in example and "completion" in example:
        return format_instruction(str(example["prompt"]), str(example["completion"]))
    else:
        raise ValueError(
            "Example must contain 'text', 'code', or both 'prompt' and 'completion' keys."
        )


class CodeDataset(Dataset):
    """
    Dataset for code generation and causal language model training.

    Supports:
      - Raw code text records: {"text": "def foo(): ..."}
      - Instruction records: {"prompt": "...", "completion": "..."}
      - Direct loading from in-memory records or JSONL / JSON files
      - Tokenization, padding, truncation, and attention mask creation
      - Causal LM label generation with ignore_index (-100) for padding
    """

    def __init__(
        self,
        data: Sequence[dict[str, Any]] | str | Path,
        tokenizer: Any = None,
        max_length: int = 256,
        pad_token_id: int = 0,
        eos_token_id: int | None = 3,
        bos_token_id: int | None = 2,
        add_bos: bool = True,
        add_eos: bool = True,
        mask_prompt: bool = False,
        ignore_index: int = -100,
    ) -> None:
        if max_length <= 1:
            raise ValueError("max_length must be greater than 1")

        self.max_length = max_length
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id
        self.add_bos = add_bos
        self.add_eos = add_eos
        self.mask_prompt = mask_prompt
        self.ignore_index = ignore_index
        self.tokenizer = tokenizer

        if isinstance(data, (str, Path)):
            self.examples = self._load_from_file(Path(data))
        else:
            self.examples = list(data)

    @staticmethod
    def _load_from_file(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if isinstance(record, dict):
                        records.append(record)
                except json.JSONDecodeError as err:
                    raise ValueError(
                        f"Invalid JSON at line {line_number} in {path}: {err}"
                    ) from err
        return records

    def __len__(self) -> int:
        return len(self.examples)

    def _encode_text(self, text: str) -> list[int]:
        if self.tokenizer is None:
            # Fallback byte encoding for tests without a tokenizer model
            return [ord(c) % 256 for c in text]

        if hasattr(self.tokenizer, "encode"):
            tokens = self.tokenizer.encode(text)
        elif callable(self.tokenizer):
            tokens = self.tokenizer(text)
        else:
            raise TypeError("tokenizer must have an encode method or be callable")

        return list(tokens)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        example = self.examples[index]

        # Check if example already contains pre-tokenized IDs
        if "input_ids" in example and isinstance(example["input_ids"], (list, Tensor)):
            raw_ids = (
                example["input_ids"].tolist()
                if isinstance(example["input_ids"], Tensor)
                else list(example["input_ids"])
            )
            prompt_len = 0
        else:
            if "prompt" in example and "completion" in example:
                prompt_text = f"<user>\n{str(example['prompt']).strip()}\n<assistant>\n"
                completion_text = str(example["completion"]).strip()

                prompt_tokens = self._encode_text(prompt_text)
                completion_tokens = self._encode_text(completion_text)

                if self.add_bos and self.bos_token_id is not None:
                    prompt_tokens = [self.bos_token_id] + prompt_tokens

                prompt_len = len(prompt_tokens)
                raw_ids = prompt_tokens + completion_tokens

                if self.add_eos and self.eos_token_id is not None:
                    raw_ids.append(self.eos_token_id)
            else:
                formatted_text = format_code_example(example)
                raw_ids = self._encode_text(formatted_text)
                if self.add_bos and self.bos_token_id is not None:
                    raw_ids = [self.bos_token_id] + raw_ids
                if self.add_eos and self.eos_token_id is not None:
                    raw_ids.append(self.eos_token_id)
                prompt_len = 0

        # Truncate to max_length
        if len(raw_ids) > self.max_length:
            raw_ids = raw_ids[: self.max_length]
            if prompt_len > self.max_length:
                prompt_len = self.max_length

        actual_len = len(raw_ids)
        pad_len = self.max_length - actual_len

        input_ids = raw_ids + [self.pad_token_id] * pad_len
        attention_mask = [1] * actual_len + [0] * pad_len

        labels = list(input_ids)
        # Pad positions are set to ignore_index
        for i in range(actual_len, self.max_length):
            labels[i] = self.ignore_index

        # Optionally mask prompt tokens so loss is only computed on completion
        if self.mask_prompt and prompt_len > 0:
            for i in range(min(prompt_len, actual_len)):
                labels[i] = self.ignore_index

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
